import unittest

import tensorflow as tf

from scripts.paper.compute_efficient_baseline_stats import synaptic_operations


class EfficientBaselineStatsTest(unittest.TestCase):
    def test_counts_conv_depthwise_and_dense_not_elementwise(self):
        with tf.Graph().as_default() as graph:
            image = tf.compat.v1.placeholder(tf.float32, [2, 8, 8, 3])
            conv = tf.nn.conv2d(image, tf.ones([3, 3, 3, 4]), 1, "SAME")
            depthwise = tf.nn.depthwise_conv2d(conv, tf.ones([3, 3, 4, 2]), [1, 1, 1, 1], "SAME")
            tf.nn.relu(depthwise + 1)
            tf.matmul(tf.ones([2, 5]), tf.ones([5, 7]))
            rows = synaptic_operations(graph)
        self.assertEqual([r["macs"] for r in rows],
                         [2 * 8 * 8 * 4 * 27, 2 * 8 * 8 * 8 * 9, 2 * 7 * 5])

    def test_counts_3d_stem_and_transposed_matmul(self):
        with tf.Graph().as_default() as graph:
            video = tf.compat.v1.placeholder(tf.float32, [2, 5, 8, 8, 1])
            tf.nn.conv3d(video, tf.ones([3, 3, 3, 1, 4]), [1, 1, 2, 2, 1], "SAME")
            tf.matmul(tf.ones([5, 2]), tf.ones([5, 7]), transpose_a=True)
            rows = synaptic_operations(graph)
        self.assertEqual([r["macs"] for r in rows], [2 * 5 * 4 * 4 * 4 * 27, 70])

    def test_rejects_dynamic_shapes(self):
        with tf.Graph().as_default() as graph:
            tf.matmul(tf.compat.v1.placeholder(tf.float32, [None, 5]), tf.ones([5, 7]))
            with self.assertRaisesRegex(ValueError, "dynamic"):
                synaptic_operations(graph)


if __name__ == "__main__":
    unittest.main()
