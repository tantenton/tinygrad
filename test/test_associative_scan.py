import unittest
from tinygrad import Tensor

class TestAssociativeScan(unittest.TestCase):
  def test_associative_scan_add_1d(self):
    t = Tensor([1, 2, 3, 4, 5, 6, 7, 8])
    res = t.associative_scan(lambda a, b: a + b, axis=0)
    self.assertEqual(res.tolist(), [1, 3, 6, 10, 15, 21, 28, 36])

  def test_associative_scan_mul_1d(self):
    t = Tensor([1, 2, 3, 4])
    res = t.associative_scan(lambda a, b: a * b, axis=0)
    self.assertEqual(res.tolist(), [1, 2, 6, 24])

  def test_associative_scan_2d_axis1(self):
    t = Tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    res = t.associative_scan(lambda a, b: a + b, axis=1)
    self.assertEqual(res.tolist(), [[1, 3, 6, 10], [5, 11, 18, 26]])

  def test_associative_scan_matmul_3d(self):
    # Tests non-commutative matrix associative scan (SSM/Kalman state space)
    m = Tensor([[[1, 1], [0, 1]], [[1, 2], [0, 1]], [[1, 3], [0, 1]]])
    res = m.associative_scan(lambda a, b: a.matmul(b), axis=0)
    self.assertEqual(res.tolist(), [[[1, 1], [0, 1]], [[1, 3], [0, 1]], [[1, 6], [0, 1]]])

  def test_associative_scan_reverse(self):
    t = Tensor([1, 2, 3, 4])
    res = t.associative_scan(lambda a, b: a + b, axis=0, reverse=True)
    self.assertEqual(res.tolist(), [10, 9, 7, 4])

if __name__ == '__main__':
  unittest.main()
