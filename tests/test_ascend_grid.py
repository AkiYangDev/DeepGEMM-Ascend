"""CPU invariants for the two Ascend 950 kernel specializations."""
from collections import Counter
from itertools import product
from math import ceil
import unittest


class AscendGridTest(unittest.TestCase):
    def test_qkv(self):
        for cores, m, n in product((28, 32), (1, 16, 127, 128, 129, 240, 256, 257, 1025), (32768, 36864)):
            bm = min(256, ceil(m / 16) * 16)
            a_m, a_n = (bm, 64) if bm <= 128 else (ceil(bm / 32) * 16, 112)
            count = ceil(m / a_m) * (1792 // a_n)
            one = m <= bm and (cores == 32 or bm <= 128)
            tasks = [i for c in range(cores) for i in range(c, count, cores) if not one or i == c]
            self.assertEqual(sorted(tasks), list(range(count)))
            bn = 512 if bm <= 128 else (256 if cores == 28 or n == 32768 or m <= bm else 192)
            tiles = []
            for c in range(cores):
                waves = ceil((n // bn - c) / cores) if cores == 28 else ceil(n / (cores * bn))
                tail = 0 if cores == 28 else n % (cores * bn) // cores
                blocks = list(range(0, n - (c * bn if cores == 28 else 0), cores * bn))
                self.assertEqual(len(blocks), waves)
                for start in blocks:
                    width = tail if tail and start + bn * cores > n else bn
                    self.assertEqual(width % 32, 0)
                    tiles.append((start + c * width, width))
            end = 0
            for start, width in sorted(tiles):
                self.assertEqual(start, end)
                end += width
            self.assertEqual(end, n)

    def test_wv_and_o(self):
        for cores, rows in product((28, 32), (1, 2, 9)):
            tiles = Counter()
            for core in range(cores):
                count = rows * (2 if core + cores < 32 else 1)
                for task in range(count):
                    shard = core + (cores if task >= rows else 0)
                    tiles[(shard, task % rows)] += 1
                    for step in range(32):
                        total_step = task * 32 + step
                        producer = core + (cores if total_step // 32 >= rows else 0)
                        self.assertEqual((producer + total_step) % 32, (shard + step) % 32)
            self.assertEqual(tiles, Counter(product(range(32), range(rows))))

    def test_mhc_interleaving(self):
        for cores, splits, height in ((28, 4, 16), (32, 8, 64)):
            for m in (16, 32):
                stride = cores // splits * m
                self.assertEqual(stride % height, 0)
                offsets = [row // height * height * splits + split * height + row % height
                           for row in range(1792) for split in range(splits)]
                self.assertEqual(sorted(offsets), list(range(1792 * splits)))


if __name__ == '__main__':
    unittest.main()
