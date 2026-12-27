import math
import tempfile
import unittest

from nlpaug.model.word_stats.tfidf import TfIdf


class TestTfIdfTermFrequency(unittest.TestCase):
    """Regression test for issue #199.

    cal_tfidf must use TF=count(word)/len(tokens) like the UDA reference,
    not TF=1/len(tokens) for every occurrence.
    """

    def test_repeated_words_use_count_tf(self):
        m = TfIdf()
        m.w2idf = {'the': 1.0, 'cat': 2.0}
        tokens = ['the', 'cat', 'the']
        out = m.cal_tfidf([0, 1, 2], tokens, normalize=False)
        # the: 2/3*1.0, cat: 1/3*2.0, the: 2/3*1.0
        self.assertAlmostEqual(2 / 3, out[0])
        self.assertAlmostEqual(2 / 3, out[1])
        self.assertAlmostEqual(2 / 3, out[2])

    def test_distinct_words_unchanged(self):
        m = TfIdf()
        m.w2idf = {'a': 1.0, 'b': 2.0, 'c': 4.0}
        tokens = ['a', 'b', 'c']
        out = m.cal_tfidf([0, 1, 2], tokens, normalize=False)
        self.assertAlmostEqual(1 / 3, out[0])
        self.assertAlmostEqual(2 / 3, out[1])
        self.assertAlmostEqual(4 / 3, out[2])

    def test_subset_idxes_still_use_full_doc_counts(self):
        m = TfIdf()
        m.w2idf = {'the': 1.0, 'cat': 1.0}
        tokens = ['the', 'the', 'cat']
        out = m.cal_tfidf([0], tokens, normalize=False)
        self.assertAlmostEqual(2 / 3, out[0])


class TestTfIdfDocumentFrequency(unittest.TestCase):
    def test_repeated_tokens_count_once_per_document(self):
        model = TfIdf(normalize=False)
        documents = [['beta', 'alpha', 'beta'], ['gamma', 'beta'], ['alpha', 'alpha'], []]
        model.train(documents)

        self.assertEqual(['beta', 'alpha', 'gamma'], list(model.w2idf))
        self.assertEqual(['beta', 'alpha', 'gamma'], model.tokens)
        self.assertAlmostEqual(math.log(2), model.w2idf['beta'])
        self.assertAlmostEqual(math.log(2), model.w2idf['alpha'])
        self.assertAlmostEqual(math.log(4), model.w2idf['gamma'])
        self.assertAlmostEqual((2 / 3 + 1 / 2) * math.log(2), model.w2tfidf['beta'])

    def test_token_present_in_every_document_has_zero_idf(self):
        model = TfIdf(normalize=False)
        model.train([['common', 'common', 'alpha'], ['common', 'beta']])
        self.assertEqual(0, model.w2idf['common'])
        self.assertEqual(0, model.w2tfidf['common'])

    def test_documents_without_repetition_are_unchanged(self):
        model = TfIdf()
        model.train([['alpha', 'beta'], ['alpha', 'gamma']])
        self.assertEqual(0, model.w2idf['alpha'])
        self.assertAlmostEqual(math.log(2), model.w2idf['beta'])
        self.assertAlmostEqual(math.log(2), model.w2idf['gamma'])
        self.assertEqual([1, 0, 0], model.tfidf_scores)

    def test_empty_documents_have_no_tokens(self):
        model = TfIdf()
        self.assertEqual({}, model.cal_idf([]))
        self.assertEqual({}, model.cal_idf([[], []]))
        self.assertEqual({'alpha': math.log(2)}, model.cal_idf([[], ['alpha', 'alpha']]))

    def test_equal_training_scores_have_uniform_probabilities(self):
        documents = [
            [['alpha']],
            [['alpha', 'alpha', 'alpha'], ['beta']],
            [['alpha', 'alpha', 'beta'], ['alpha', 'beta']],
        ]
        for corpus in documents:
            with self.subTest(corpus=corpus):
                model = TfIdf()
                model.train(corpus)
                self.assertEqual(len(model.tokens), len(model.tfidf_scores))
                for probability in model.tfidf_scores:
                    self.assertAlmostEqual(1 / len(model.tokens), probability)
                self.assertAlmostEqual(1, sum(model.tfidf_scores))
                self.assertTrue(all(token in model.tokens for token in model.predict(None, top_k=5)))

    def test_corrected_model_can_be_saved_and_loaded(self):
        model = TfIdf()
        model.train([['alpha', 'alpha', 'alpha'], ['beta']])
        with tempfile.TemporaryDirectory() as directory:
            model.save(directory)
            loaded = TfIdf(model_path=directory)
        self.assertEqual(model.w2idf, loaded.w2idf)
        self.assertEqual(model.w2tfidf, loaded.w2tfidf)
        self.assertEqual(model.tokens, loaded.tokens)
        self.assertEqual(5, len(loaded.predict(None, top_k=5)))


if __name__ == '__main__':
    unittest.main()
