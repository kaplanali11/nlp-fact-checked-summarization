import unittest

from src.baseline.textrank import (
    summarize_textrank, split_sentences, tokenize_turkish, textrank_sentence_scores,
)
from src.baseline.evaluator import rouge_scores, bleu_score, corpus_bleu_score
from src.baseline.compare_models import validate_rows, evaluate, PREDICTION_COLUMNS, PRIMARY_MODELS, ZERO_SHOT_COLUMNS


class TestTextRank(unittest.TestCase):
    def test_split(self):
        self.assertEqual(len(split_sentences('Bir cümle. İkinci cümle.')), 2)

    def test_turkish_lower(self):
        self.assertEqual(tokenize_turkish('İZMİR IŞIK'), ['izmir', 'ışık'])

    def test_summary_is_extractive(self):
        text = 'Kediler evde uyuyor. Köpekler parkta oynuyor. Kediler bahçede geziyor.'
        result = summarize_textrank(text, sentence_count=2)
        self.assertEqual(result, 'Kediler evde uyuyor. Kediler bahçede geziyor.')

    def test_single_sentence(self):
        self.assertEqual(summarize_textrank('Bugün yağmur yağdı.'), 'Bugün yağmur yağdı.')

    def test_single_word(self):
        self.assertEqual(summarize_textrank('ve'), 've')

    def test_empty(self):
        self.assertEqual(summarize_textrank('   '), '')

    def test_stopwords_only(self):
        self.assertEqual(summarize_textrank('Ve. Bu. İçin.'), 'Ve. Bu.')

    def test_no_shared_words(self):
        self.assertEqual(summarize_textrank('Kedi. Deniz. Kitap.'), 'Kedi. Deniz.')

    def test_punctuation_only(self):
        self.assertEqual(summarize_textrank('!. ?. ...'), '!. ?.')

    def test_invalid_count(self):
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                summarize_textrank('Bir cümle.', count)

    def test_invalid_text(self):
        with self.assertRaises(TypeError):
            summarize_textrank(None)

    def test_rank_normalized(self):
        scores = textrank_sentence_scores(['Kedi evde.', 'Kedi bahçede.', 'Deniz.'])
        self.assertAlmostEqual(sum(scores), 1.0)
        self.assertGreater(scores[0], scores[2])


class TestMetrics(unittest.TestCase):
    def test_identical_rouge(self):
        self.assertEqual(rouge_scores('Merhaba dünya, güzel dünya.', 'Merhaba dünya, güzel dünya.'),
                         {'ROUGE-1': 1, 'ROUGE-2': 1, 'ROUGE-L': 1})

    def test_empty_rouge(self):
        self.assertEqual(rouge_scores('', 'Bir metin.'), {'ROUGE-1': 0, 'ROUGE-2': 0, 'ROUGE-L': 0})

    def test_known_rouge(self):
        score = rouge_scores('a b c', 'a b d')
        self.assertAlmostEqual(score['ROUGE-1'], 2/3)
        self.assertAlmostEqual(score['ROUGE-2'], 1/2)
        self.assertAlmostEqual(score['ROUGE-L'], 2/3)

    def test_repeated_words_clipped(self):
        self.assertAlmostEqual(rouge_scores('kedi kedi kedi', 'kedi')['ROUGE-1'], 0.5)

    def test_turkish_case_rouge(self):
        self.assertEqual(rouge_scores('İZMİR IŞIK', 'izmir ışık')['ROUGE-2'], 1)

    def test_identical_bleu(self):
        self.assertAlmostEqual(bleu_score('Bugün hava çok güzel.', 'Bugün hava çok güzel.'), 1)

    def test_empty_and_short_bleu(self):
        self.assertEqual(bleu_score('', 'Bir metin.'), 0)
        self.assertEqual(bleu_score('bir iki', 'bir iki'), 0)

    def test_corpus_bleu(self):
        candidates = ['a b c d', 'e f g h']
        references = ['a b c d', 'e f g h']
        self.assertAlmostEqual(corpus_bleu_score(candidates, references), 1)
        with self.assertRaises(ValueError):
            corpus_bleu_score(candidates, references[:1])

    def test_bleu_brevity_penalty(self):
        import math
        self.assertAlmostEqual(bleu_score('a b c d', 'a b c d e'), math.exp(-0.25))


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.row = {'clean_text': 'Bugün hava çok güzel.', 'clean_summary': 'Bugün hava çok güzel.',
                    'lora_kisa': 'Bugün hava çok güzel.',
                    'lora_orta': 'Bugün hava çok güzel.',
                    'lora_uzun': 'Bugün hava çok güzel.',
                    'zero_shot_kisa': 'Bugün hava çok güzel.',
                    'zero_shot_orta': 'Bugün hava çok güzel.',
                    'zero_shot_uzun': 'Bugün hava çok güzel.'}

    def test_exact_match(self):
        self.assertEqual(validate_rows([self.row], [self.row], expected_count=1), [1])

    def test_wrong_reference(self):
        with self.assertRaises(ValueError):
            validate_rows([self.row], [dict(self.row, clean_summary='Farklı.')], expected_count=1)

    def test_missing_prediction(self):
        with self.assertRaises(ValueError):
            validate_rows([dict(self.row, lora_orta='')], [self.row], expected_count=1)

    def test_duplicate_k3(self):
        with self.assertRaises(ValueError):
            validate_rows([self.row, self.row], [self.row], expected_count=2)

    def test_ambiguous_k1(self):
        with self.assertRaises(ValueError):
            validate_rows([self.row], [self.row, self.row], expected_count=1)

    def test_wrong_count(self):
        with self.assertRaises(ValueError):
            validate_rows([self.row], [self.row])

    def test_evaluate_all_modes(self):
        aggregate, details, predictions = evaluate([self.row], [1])
        self.assertEqual(predictions, [self.row["clean_text"]])
        self.assertEqual(len(aggregate), 7)
        self.assertEqual(len(details), 7)
        self.assertEqual([r["model"] for r in aggregate], ["TextRank", *PREDICTION_COLUMNS])
        for row in aggregate:
            self.assertEqual(row['samples'], 1)
            self.assertAlmostEqual(row['ROUGE-L'], 1)
            self.assertAlmostEqual(row['BLEU'], 1)

    def test_missing_short(self):
        row = dict(self.row)
        del row['lora_kisa']
        with self.assertRaisesRegex(ValueError, 'lora_kisa'):
            validate_rows([row], [self.row], expected_count=1)

    def test_missing_long(self):
        with self.assertRaisesRegex(ValueError, 'lora_uzun'):
            validate_rows([dict(self.row, lora_uzun='')], [self.row], expected_count=1)

    def test_distinct_modes_use_correct_columns(self):
        row = dict(self.row, lora_kisa='Bugün hava', lora_uzun='Bugün hava çok güzel ve sıcak.',
                   zero_shot_kisa='Bugün', zero_shot_orta='Bugün hava güzel',
                   zero_shot_uzun='Bugün hava çok güzel ve oldukça sıcak.')
        aggregate, details, _ = evaluate([row], [1])
        for model, column in PREDICTION_COLUMNS.items():
            detail = next(d for d in details if d['model'] == model)
            self.assertEqual(detail['ROUGE-L'], rouge_scores(row[column], row['clean_summary'])['ROUGE-L'])
        self.assertEqual([r['avg_summary_tokens'] for r in aggregate], [4, 2, 4, 6, 1, 3, 7])

    def test_missing_zero_shot_columns(self):
        for column in ZERO_SHOT_COLUMNS.values():
            with self.subTest(column=column):
                row = dict(self.row)
                del row[column]
                with self.assertRaisesRegex(ValueError, column):
                    validate_rows([row], [self.row], expected_count=1)

    def test_empty_zero_shot_predictions(self):
        for column in ZERO_SHOT_COLUMNS.values():
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, column):
                validate_rows([dict(self.row, **{column: ' '})], [self.row], expected_count=1)

    def test_primary_models_exclude_zero_shot(self):
        aggregate, _, _ = evaluate([self.row], [1])
        primary = [r['model'] for r in aggregate if r['model'] in PRIMARY_MODELS]
        self.assertEqual(primary, ['TextRank', 'Fine-tuned mT5 (LoRA, kisa)',
                                  'Fine-tuned mT5 (LoRA, orta)', 'Fine-tuned mT5 (LoRA, uzun)'])


if __name__ == '__main__':
    unittest.main()
