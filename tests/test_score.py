import pathlib
import sys
import unittest

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from score import scores

class ScoreTests(unittest.TestCase):
    def test_omitted_punctuation_and_wrong_character(self):
        self.assertEqual(list(scores('春风，花开','春风花，')),
                         [('han',4,3,1),('nonspace',5,4,2)])
    def test_wrapped(self):
        self.assertEqual(list(scores('山 川\n12','山川12')),
                         [('han',2,2,0),('nonspace',4,4,0)])
    def test_missing_and_extra(self):
        self.assertEqual(list(scores('晴天','晴□'))[0],('han',2,1,1))
        self.assertEqual(list(scores('晴天','晴天啊'))[0],('han',2,3,1))
        self.assertEqual(list(scores('晴天',''))[0],('han',2,0,2))
    def test_no_han(self):
        self.assertEqual(list(scores('12:34','12:35'))[0],('han',0,0,None))

if __name__=='__main__':unittest.main()
