import tensorflow as tf
import evaluate
from tqdm import tqdm
import numpy as np
import zarr
import time
from pathlib import Path
from .ctc_decoders import CTCPrefixBeamDecoder, load_grammar
from tf_keras.callbacks import Callback


def _extract_reference_tokens(y_row):
    y_arr = y_row.numpy() if hasattr(y_row, 'numpy') else y_row
    y_arr = np.asarray(y_arr)

    seq_len = int(y_arr[-2])
    label_tokens = y_arr[:-2]

    seq_len = max(0, min(seq_len, label_tokens.shape[0]))
    return [str(int(x)) for x in label_tokens[:seq_len]]


def _extract_logit_len(y_row, default_time_dim):
    y_arr = y_row.numpy() if hasattr(y_row, 'numpy') else y_row
    y_arr = np.asarray(y_arr)

    logit_len = int(y_arr[-1])
    return max(0, min(logit_len, int(default_time_dim)))

# --- WER Callback with TensorBoard Logging ---
class WERCallback(tf.keras.callbacks.Callback):
    def __init__(self, val_data, blank_index, log_dir=None, model=None):
        super().__init__()
        self.val_data = val_data
        self.blank_index = blank_index
        self.wer_metric = evaluate.load("wer")
        self.writer = None
        self.log_dir = log_dir
        if model is not None:
            self.modell = model

    def on_train_begin(self, logs=None):
        if self.log_dir is not None:
            self.writer = tf.summary.create_file_writer(self.log_dir)

    def on_epoch_end(self, epoch, logs=None, verbose=False):
        all_references = []
        all_predictions = []
        for batch in tqdm(self.val_data):
            x, yw = batch
            # x: (B*T, ...), yw: (B, max_words+1)
            # Model expects (B*T, ...), but we need to recover batch size and time dim
            y_pred = self.modell.predict(x, verbose=0)
            # y_pred: (B*T, vocab_size)
            batch_size = yw.shape[0]
            # max_words = yw.shape[1] - 1
            time_dim = y_pred.shape[0] // batch_size
            vocab_size = y_pred.shape[1]
            y_pred_reshaped = y_pred.reshape((batch_size, time_dim, vocab_size))
            y_pred_labels = np.argmax(y_pred_reshaped, axis=-1)  # (batch_size, time_dim)
            yw_np = yw.numpy() if hasattr(yw, 'numpy') else yw
            for i in range(batch_size):
                reference = _extract_reference_tokens(yw_np[i])
                valid_time = _extract_logit_len(yw_np[i], time_dim)
                pred_sequence = y_pred_labels[i][:valid_time]
                # Remove blanks
                pred_sequence = [str(int(p)) for p in pred_sequence if p != self.blank_index]
                all_references.append(' '.join(reference))
                all_predictions.append(' '.join(pred_sequence))
        wer_score = self.wer_metric.compute(predictions=all_predictions, references=all_references)

        if self.writer is not None:
            with self.writer.as_default():
                tf.summary.scalar('val_WER', wer_score, step=epoch)
                self.writer.flush()
        if verbose:
            return wer_score, all_references, all_predictions
        

    def on_epoch_end_viterbi(self, epoch, logs=None, verbose=False, possible_sentences_file=None, zarr_data_path=None):
        """
        Compute WER using Viterbi decoding constrained to valid sentences.
        
        Args:
            epoch: Current epoch number
            logs: Training logs
            verbose: If True, return detailed results
            possible_sentences_file: Path to file containing valid sentences (one per line, space-separated words)
            zarr_data_path: Path to zarr dataset containing vocabulary
            
        Returns:
            If verbose=True: (wer_score, all_references, all_predictions)
            Otherwise: None (logs to TensorBoard)
        """
        if possible_sentences_file is None:
            raise ValueError("possible_sentences_file must be provided for Viterbi decoding.")
        
        if zarr_data_path is None:
            raise ValueError("zarr_data_path must be provided to access vocabulary.")
        
        # Load vocabulary from zarr dataset
        dataset_zarr = zarr.open(zarr_data_path, mode='r')
        vocabulary = list(dataset_zarr.attrs.get('vocabulary', []))
        word_to_idx = {word: i for i, word in enumerate(vocabulary)}
        idx_to_word = {i: word for word, i in word_to_idx.items()}
        
        # Load valid sentences from file
        valid_sentences = self._load_valid_sentences(possible_sentences_file, word_to_idx)
        
        all_references = []
        all_predictions = []
        
        for batch in tqdm(self.val_data):
            x, yw = batch
            # Get model predictions
            y_pred = self.modell.predict(x, verbose=0)
            # y_pred: (B*T, vocab_size) - raw logits or probabilities
            
            batch_size = yw.shape[0]
            time_dim = y_pred.shape[0] // batch_size
            vocab_size = y_pred.shape[1]
            
            # Reshape to (batch_size, time_dim, vocab_size)
            y_pred_reshaped = y_pred.reshape((batch_size, time_dim, vocab_size))
            
            y_pred_log_probs = y_pred_reshaped
            # y_pred_probs = tf.nn.softmax(y_pred_reshaped, axis=-1)  # Convert to probabilities
            # Convert to log probabilities for numerical stability
            # y_pred_log_probs = np.log(y_pred_probs + 1e-10)  # Then to log-probs
            
            yw_np = yw.numpy() if hasattr(yw, 'numpy') else yw
            
            for i in range(batch_size):
                # Get ground truth
                reference = _extract_reference_tokens(yw_np[i])
                valid_time = _extract_logit_len(yw_np[i], time_dim)
                
                # Get prediction using Viterbi decoding
                log_probs = y_pred_log_probs[i][:valid_time]  # (valid_time, vocab_size)
                viterbi_pred = self._viterbi_decode(log_probs, valid_sentences, idx_to_word)
                
                all_references.append(' '.join(reference))
                all_predictions.append(' '.join(viterbi_pred))
        
        wer_score = self.wer_metric.compute(predictions=all_predictions, references=all_references)
        
        if self.writer is not None:
            with self.writer.as_default():
                tf.summary.scalar('val_WER_viterbi', wer_score, step=epoch)
                self.writer.flush()
        
        if verbose:
            return wer_score, all_references, all_predictions

    def on_epoch_end_beam_search(
        self,
        epoch,
        logs=None,
        verbose=False,
        possible_sentences_file=None,
        zarr_data_path=None,
        beam_width=16,
        max_candidates_per_step=12,
    ):
        """
        Compute WER using constrained beam search.

        Beam search is constrained to prefixes of valid sentences only,
        with explicit handling for silence/blank predictions and repeated
        frame-level predictions of the same token.
        """
        if possible_sentences_file is None:
            raise ValueError("possible_sentences_file must be provided for beam decoding.")

        if zarr_data_path is None:
            raise ValueError("zarr_data_path must be provided to access vocabulary.")

        import zarr
        vocabulary = list(zarr.open(zarr_data_path, mode='r').attrs['vocabulary'])
        word_to_index = {word: index for index, word in enumerate(vocabulary)}
        decoder = CTCPrefixBeamDecoder(self.blank_index, beam_width, max_candidates_per_step,
                                       load_grammar(possible_sentences_file, word_to_index))

        all_references = []
        all_predictions = []

        for batch in tqdm(self.val_data):
            x, yw = batch
            y_pred = self.modell.predict(x, verbose=0)

            batch_size = yw.shape[0]
            time_dim = y_pred.shape[0] // batch_size
            vocab_size = y_pred.shape[1]

            y_pred_reshaped = y_pred.reshape((batch_size, time_dim, vocab_size))
            y_pred_scores = y_pred_reshaped

            yw_np = yw.numpy() if hasattr(yw, 'numpy') else yw

            for i in range(batch_size):
                reference = _extract_reference_tokens(yw_np[i])
                valid_time = _extract_logit_len(yw_np[i], time_dim)

                # Use the decoder to get predictions as word index tuples
                pred_indices = decoder.decode(y_pred_scores[i][:valid_time]).tokens
                pred_tokens = [str(int(idx)) for idx in pred_indices]

                all_references.append(' '.join(reference))
                all_predictions.append(' '.join(pred_tokens))

        wer_score = self.wer_metric.compute(predictions=all_predictions, references=all_references)

        if self.writer is not None:
            with self.writer.as_default():
                tf.summary.scalar('val_WER_beam', wer_score, step=epoch)
                self.writer.flush()

        if verbose:
            return wer_score, all_references, all_predictions
    
    def _load_valid_sentences(self, possible_sentences_file, word_to_idx):
        """
        Load valid sentences from file and convert to word index sequences.
        
        Args:
            possible_sentences_file: Path to file with sentences (one per line, space-separated words)
            word_to_idx: Dictionary mapping words to indices
            
        Returns:
            List of valid sentences as word index sequences
        """
        valid_sentences = []
        
        with open(possible_sentences_file, 'r') as f:
            for line in f:
                words = line.strip().split()
                # Convert words to indices, skip unknown words
                word_indices = [word_to_idx[w] for w in words if w in word_to_idx]
                if word_indices:  # Only add non-empty sentences
                    valid_sentences.append(word_indices)
        
        return valid_sentences
    
    def _viterbi_decode(self, log_probs, valid_sentences, idx_to_word):
        """
        Decode using Viterbi algorithm constrained to valid sentences.
        
        Instead of standard HMM Viterbi, this implementation:
        1. Tries to align each valid sentence against the prediction sequence
        2. Uses dynamic programming to find best alignment
        3. Handles repeated predictions and silence tokens
        
        Args:
            log_probs: (time_dim, vocab_size) log probability matrix
            valid_sentences: List of valid word index sequences
            idx_to_word: Mapping from index to word string
            
        Returns:
            List of predicted word indices as strings
        """
        time_dim = log_probs.shape[0]
        
        best_score = float('-inf')
        best_sentence_idx = 0
        best_alignment_indices = []
        
        # For each valid sentence, compute alignment score
        for sent_idx, sentence in enumerate(valid_sentences):
            score, alignment_indices = self._compute_alignment_score(
                log_probs, sentence, time_dim
            )
            
            if score > best_score:
                best_score = score
                best_sentence_idx = sent_idx
                best_alignment_indices = alignment_indices
        
        # Convert best sentence to string indices
        best_sentence = valid_sentences[best_sentence_idx]
        return [str(int(w)) for w in best_sentence]
    
    def _compute_alignment_score(self, log_probs, sentence, time_dim):
        """
        Compute the score of aligning a sentence to the prediction sequence.
        
        Uses dynamic programming to allow:
        - Skipping time steps (for silence/blanks)
        - Multiple time steps per word (for longer phonetic realizations)
        - Consecutive identical predictions (double predictions)
        
        Args:
            log_probs: (time_dim, vocab_size) log probabilities
            sentence: List of word indices
            time_dim: Number of time steps
            
        Returns:
            (score, alignment_indices): Best alignment score and indices
        """
        num_words = len(sentence)
        
        # DP table: dp[t][w] = (best_score_up_to_time_t_and_word_w, path)
        # Initialize with negative infinity
        dp = [[float('-inf') for _ in range(num_words + 1)] for _ in range(time_dim + 1)]
        path = [[[] for _ in range(num_words + 1)] for _ in range(time_dim + 1)]
        
        # Base case: no words matched, no time consumed
        dp[0][0] = 0.0
        
        # Fill DP table
        for t in range(time_dim):
            for w in range(num_words + 1):
                if dp[t][w] == float('-inf'):
                    continue
                
                current_score = dp[t][w]
                
                # Option 1: Stay at current word (silence or repeated prediction)
                # Get score for silence/blank (typically word with index 0 or special token)
                if t + 1 <= time_dim:
                    silence_score = log_probs[t, 0]  # Assuming word 0 is silence/blank
                    if current_score + silence_score > dp[t + 1][w]:
                        dp[t + 1][w] = current_score + silence_score
                        path[t + 1][w] = path[t][w] + [0]  # Use blank/silence
                
                # Option 2: Advance to next word
                if w < num_words and t + 1 <= time_dim:
                    next_word = sentence[w]
                    word_score = log_probs[t, next_word]
                    
                    # Handle double predictions: allow staying on same word for one more step
                    if (w == 0 or sentence[w] != sentence[w - 1]) and current_score + word_score > dp[t + 1][w + 1]:
                        dp[t + 1][w + 1] = current_score + word_score
                        path[t + 1][w + 1] = path[t][w] + [next_word]
        
        # Find best ending position
        best_score = float('-inf')
        best_w = 0
        best_path = []
        
        for w in range(num_words, num_words + 1):  # Must match all words
            if w == num_words:
                # Can consume remaining time with silence
                for t in range(num_words, time_dim + 1):
                    if dp[t][w] > best_score:
                        best_score = dp[t][w]
                        best_w = w
                        best_path = path[t][w] + [0] * (time_dim - t)
            
            if dp[time_dim][w] > best_score:
                best_score = dp[time_dim][w]
                best_w = w
                best_path = path[time_dim][w]
        
        # Extract sentence from best path (filter out silence tokens and duplicates)
        alignment_indices = []
        for idx in best_path:
            if idx != 0 and (not alignment_indices or alignment_indices[-1] != idx):
                alignment_indices.append(idx)
        
        # Ensure we return the actual sentence words
        alignment_indices = sentence[:len(alignment_indices)]
        
        return best_score, alignment_indices


class WERWithNoDuplicatesCallback(Callback):
    """
    Keras callback to compute Word Error Rate (WER) and
    WER without consecutive duplicate words on validation data periodically.
    Logs values to TensorBoard if log_dir is provided.
    Runs every `compute_every` epochs.
    Quantized ModularModel inference uses an exact-parity-gated graph; float
    models and explicit eager opt-out retain their original predict path.
    """
    def __init__(self, val_data, blank_index, log_dir=None, dataset_name="Validation", compute_every=1,
                 quantized_execution="graph"):
        super().__init__()
        if quantized_execution not in ("graph", "eager"):
            raise ValueError("quantized_execution must be graph or eager")
        self.val_data = val_data
        self.blank_index = blank_index
        self.dataset_name = dataset_name
        self.wer_metric = evaluate.load("wer")
        self.writer = None
        self.log_dir = log_dir
        self.compute_every = compute_every
        self.quantized_execution = quantized_execution
        self._graph_forward = None
        self.last_profile = None

    def set_model(self, model):
        super().set_model(model)
        self._graph_forward = None
        if self.quantized_execution == "graph" and getattr(model, "mode", None) == "quantized":
            from models.modular_model import ModularModel
            from utils.inference_backends import QuantizedGraphForward
            if isinstance(model, ModularModel):
                # Match ModularModel.predict's direct call boundary exactly.
                # Keep variable reads live: no snapshots, frozen graphs or .predict patching.
                self._graph_forward = QuantizedGraphForward(model.call)

    def on_train_begin(self, logs=None):
        if self.log_dir is not None:
            self.writer = tf.summary.create_file_writer(self.log_dir)

    def on_epoch_end(self, epoch, logs=None):
        # Only run every N epochs
        if (epoch + 1) % self.compute_every != 0:
            return

        started = time.perf_counter()
        forward_seconds = 0.0
        batches = 0
        # Weights and quantizer state can change during training. Revalidate each
        # WER pass, but retain the graph and permanently retain any eager fallback.
        if self._graph_forward is not None and self._graph_forward.failure is None:
            self._graph_forward.checked = 0
        all_references = []
        all_predictions = []

        # Compute predictions for the entire validation set
        for batch in tqdm(self.val_data, desc=f"Computing {self.dataset_name} WER"):
            x, y_true = batch
            forward_started = time.perf_counter()
            if self._graph_forward is None:
                y_pred = self.model.predict(x, verbose=0)
            else:
                output = self._graph_forward(x)
                y_pred = output.numpy() if hasattr(output, "numpy") else np.asarray(output)
            forward_seconds += time.perf_counter() - forward_started
            batches += 1
            batch_size = y_true.shape[0]
            time_dim = y_pred.shape[0] // batch_size
            vocab_size = y_pred.shape[1]

            # Reshape and decode predictions
            y_pred_reshaped = y_pred.reshape((batch_size, time_dim, vocab_size))
            y_pred_labels = np.argmax(y_pred_reshaped, axis=-1)

            y_true_np = y_true.numpy() if hasattr(y_true, 'numpy') else y_true
            for i in range(batch_size):
                reference = _extract_reference_tokens(y_true_np[i])
                valid_time = _extract_logit_len(y_true_np[i], time_dim)
                pred_sequence = y_pred_labels[i][:valid_time]
                # Remove blank tokens
                pred_sequence = [str(int(p)) for p in pred_sequence if p != self.blank_index]

                all_references.append(' '.join(reference))
                all_predictions.append(' '.join(pred_sequence))

        # Compute standard WER
        wer_score = self.wer_metric.compute(predictions=all_predictions, references=all_references)

        # Compute WER without consecutive duplicates
        all_predictions_no_dups = []
        for pred in all_predictions:
            words = pred.split()
            if not words:
                all_predictions_no_dups.append('')
                continue
            pred_no_dups = [words[0]]
            for w in words[1:]:
                if w != pred_no_dups[-1]:
                    pred_no_dups.append(w)
            all_predictions_no_dups.append(' '.join(pred_no_dups))
        wer_no_dups = self.wer_metric.compute(predictions=all_predictions_no_dups, references=all_references)

        execution = (dict(self._graph_forward.report) if self._graph_forward is not None
                     else {"mode": "model_predict"})
        if self._graph_forward is not None and self._graph_forward.function is not None:
            execution["traces"] = self._graph_forward.function.experimental_get_tracing_count()
        self.last_profile = {"epoch": epoch, "batches": batches, "samples": len(all_references),
                             "forward_seconds_including_trace_and_parity": forward_seconds,
                             "wer_pass_seconds": time.perf_counter() - started,
                             "wer": float(wer_score), "wer_no_duplicates": float(wer_no_dups),
                             "execution": execution}
        if self.log_dir is not None:
            from utils.experiment_provenance import write_json
            write_json(Path(self.log_dir) / "execution" / f"epoch_{epoch:04d}.json", self.last_profile)

        # Log to TensorBoard
        if self.writer is not None:
            with self.writer.as_default():
                tf.summary.scalar(f'{self.dataset_name}_WER', wer_score, step=epoch)
                tf.summary.scalar(f'{self.dataset_name}_WER_no_dups', wer_no_dups, step=epoch)
                self.writer.flush()

        # Print to console
        print(f"Epoch {epoch+1}: {self.dataset_name} WER = {wer_score:.4f}, WER without duplicates = {wer_no_dups:.4f}")
