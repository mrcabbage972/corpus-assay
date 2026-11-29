import unittest, numpy as np
from lexical import Index,numeric,tokens,features,spans
from code_fingerprint import fingerprint, Unsupported

class Lexical(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(numeric('Fifty-seven apples and twenty one pears.'),'57 apples and 21 pears.')
        self.assertEqual(tokens('not x > 7'),'not x > 7'.split())
    def test_local_max_and_repeat(self):
        i=Index(['Avery got 42 apples from Blake','Morgan has 88 pears and gave 71 to Dana','A ferry crossed a harbor'],kind='hybrid',maxshare=1)
        d='Avery got 42 apples from Blake';s=i.scores([d,d+' '+d,d+' '+('unrelated words '*100)],local=True)
        np.testing.assert_allclose(s[:,0],np.ones(3),atol=1e-6)
    def test_distinct_features(self):
        f=features(['42','42','blake','avery'],'hybrid');self.assertIn('u:42',f);self.assertNotIn('n:42:42',f)
    def test_zero_features(self):
        i=Index(['the and a','the and'],kind='unigram');self.assertTrue(np.all(i.scores(['the and'])==0))
    def test_weighted_subset(self):
        i=Index(['alpha beta gamma delta','alpha lambda omega','beta kappa theta'],kind='unigram',maxshare=1)
        s=i.scores(['alpha','alpha beta','alpha beta gamma delta'])[:,0];self.assertTrue(0<s[0]<s[1]<s[2]+1e-6);self.assertAlmostEqual(float(s[2]),1,places=6)
class Code(unittest.TestCase):
    def test_rename(self):
        a='def f(xs):\n    return [x+3 for x in xs if x>4]';b='def g(data):\n    return [num + 3 for num in data if num > 4] # comment';self.assertEqual(fingerprint(a),fingerprint(b))
        self.assertNotEqual(fingerprint(a),fingerprint(b.replace('> 4','> 5')));self.assertNotEqual(fingerprint(a),fingerprint(b.replace('+ 3','- 3')))
    def test_external_names_preserved(self):
        a='def f(x):\n    return api.transform(x)';b='def q(y):\n    return api.convert(y)';self.assertNotEqual(fingerprint(a),fingerprint(b))
    def test_nested_scope(self):
        a='def f(x):\n    return [x+1 for x in x]';b='def g(data):\n    return [n+1 for n in data]';self.assertEqual(fingerprint(a),fingerprint(b))
    def test_reject_dynamic(self):
        for a in ['def f(x):\n    return locals()', 'def f(x):\n    return lambda y: y+x', 'def f(x):\n    global v\n    return v+x']:
            with self.assertRaises(Unsupported):fingerprint(a)
if __name__=='__main__':unittest.main()
