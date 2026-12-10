import io
import random
import numpy as np
import tf_keras

from cnn2snn import set_akida_version, AkidaVersion
import tensorflow as tf
from utils.custom_ctc_loss import BatchUnsqueezeCTCLoss
# from PIL import Image

def evaluate_int_expression_str(string):
    from sympy import sympify
    """Evaluateu numeric expression string (e.g. "5*4/2 + 1").

    Args:
        string (str): expression string
    """
    return int(sympify(string, evaluate=True))

def yaml_to_dict(yaml_file):
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver('num_eval', evaluate_int_expression_str, replace=True)
    if isinstance(yaml_file, str):
        with open(yaml_file, "r") as yamlfile:    
            yaml_dict = OmegaConf.load(yamlfile)
    elif isinstance(yaml_file, io.TextIOWrapper):
        yaml_dict = OmegaConf.load(yaml_file)
    yaml_dict = OmegaConf.to_container(yaml_dict, resolve=True)
    return yaml_dict

# def set_seed_everywhere(seed):
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)
#     np.random.seed(seed)
#     random.seed(seed)

# def load_image(image_path):
#     image = Image.open(image_path).convert('RGB')
#     image = np.array(image)
#     return image

custom_objects = {
    'BatchUnsqueezeCTCLoss': BatchUnsqueezeCTCLoss
}

def load_model_from_checkpoint(checkpoint_path):
    with set_akida_version(AkidaVersion.v1):
        model = tf_keras.models.load_model(checkpoint_path, custom_objects=custom_objects)
    return model

def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf_keras.utils.set_random_seed(seed)