"""Golden predictions of the bundled release (model.npz).

These lock the released behaviour: feature hashing, cleanup, the MLP and the
acceptance policy together. A refactor may change internals, but these outputs
must not move unless the release itself is replaced on purpose.

Confidence is compared to four decimal places: the arithmetic is float32 and
BLAS builds may differ in the last bits, but not in the fourth decimal.
"""

import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from language_detector import LanguageDetector  # noqa: E402

CASES = [
    ("Nie mogę zalogować się do konta po zmianie hasła.", "pl", "pl", 0.999997),
    ("I cannot sign in to my account after changing my password.", "en", "en", 0.989420),
    ("Ich kann mich nach der Passwortänderung nicht anmelden.", "de", "de", 0.999777),
    ("Non riesco ad accedere al mio account dopo aver cambiato la password.", "it", "it", 0.999789),
    ("No puedo iniciar sesión en mi cuenta después de cambiar la contraseña.", "es", "es", 0.998814),
    ("Não consigo entrar na minha conta depois de mudar a palavra-passe.", "pt", "pt", 1.000000),
    ("パスワードを変更した後、アカウントにログインできません。", "ja", "ja", 1.000000),
    ("비밀번호를 변경한 후 계정에 로그인할 수 없습니다.", "ko", "ko", 1.000000),
    ("بعد تغيير كلمة المرور، لا أستطيع تسجيل الدخول إلى حسابي.", "ar", "ar", 0.999951),
    ("После смены пароля я не могу войти в свою учётную запись.", "ru", "ru", 0.998336),
    ("Şifremi değiştirdikten sonra hesabıma giriş yapamıyorum.", "tr", "tr", 0.999978),
    ("密码修改后我无法登录我的账户。", "zh", "zh", 1.000000),
    ("Tôi không thể đăng nhập vào tài khoản sau khi đổi mật khẩu.", "vi", "vi", 1.000000),
]

# (text, accepted label or "und", best language, confidence)
SHORT_CASES = [
    ("dzięki", "pl", "pl", 0.999984),
    ("danke schön", "de", "de", 0.999816),
    ("merci beaucoup", "fr", "fr", 0.956191),
    ("ok", "und", "en", 0.193728),
    ("test", "und", "mt", 0.128714),
]


class GoldenReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = LanguageDetector(ROOT / "model.npz")

    def test_full_sentences(self):
        for text, expected, best, confidence in CASES:
            with self.subTest(text=text[:30]):
                self.assertEqual(self.detector.predict(text), expected)
                details = self.detector.predict_details(text)
                self.assertEqual(details["best_language"], best)
                self.assertEqual(details["language"], expected)
                self.assertAlmostEqual(details["confidence"], confidence, places=4)

    def test_short_and_abstained_inputs(self):
        for text, expected, best, confidence in SHORT_CASES:
            with self.subTest(text=text):
                details = self.detector.predict_details(text)
                self.assertEqual(details["language"], expected)
                self.assertEqual(details["best_language"], best)
                self.assertAlmostEqual(details["confidence"], confidence, places=4)


if __name__ == "__main__":
    unittest.main()
