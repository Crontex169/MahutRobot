"""
Entegrasyon testleri: VoiceCommander Orkestrasyon Sınıfı.
"""

import unittest

import numpy as np

from mahut_kol.speech import (
    AudioRecorder,
    CommandParser,
    STTEngine,
    VoiceCommander,
    turkish_lower,
)
from mahut_kol.speech.voice_commander import apply_confirmation


class DummySTT:
    """Testler için sahte STT motoru."""
    def __init__(self, return_text="Kırmızı küpü al yeşil silindirin sağına koy"):
        self.return_text = return_text

    def transcribe(self, audio, language="tr"):
        return {
            "text": self.return_text,
            "language": language,
            "duration": 1.0,
        }


class DummyRecorder:
    """Testler için sahte ses kaydedici."""
    def record_push_to_talk(self, *args, **kwargs):
        return np.zeros(16000, dtype=np.float32)

    def record_vad(self, *args, **kwargs):
        return np.zeros(16000, dtype=np.float32)


class TestVoiceCommander(unittest.TestCase):
    def test_package_exports(self):
        """Paket başlığından tüm temel sınıfların aktarıldığını doğrula."""
        self.assertTrue(callable(VoiceCommander))
        self.assertTrue(callable(CommandParser))
        self.assertTrue(callable(STTEngine))
        self.assertTrue(callable(AudioRecorder))
        self.assertTrue(callable(turkish_lower))

    def test_process_text(self):
        """Doğrudan metin iletiminin doğru çözümlendiğini test et."""
        commander = VoiceCommander(
            stt_engine=DummySTT(),
            recorder=DummyRecorder(),
        )
        res = commander.process_text("Mavi silindiri it")
        self.assertTrue(res["valid"])
        self.assertEqual(res["action"], "push")
        self.assertEqual(res["manipulated_object"], "blue_cylinder")

    def test_listen_and_parse_with_mock(self):
        """Sahte bileşenlerle ses yakalama -> STT -> komut çözümleme pipeline'ını test et."""
        dummy_stt = DummySTT("Kırmızı küpü al yeşil silindirin sağına koy")
        dummy_rec = DummyRecorder()
        commander = VoiceCommander(stt_engine=dummy_stt, recorder=dummy_rec)

        transcript, cmd = commander.listen_and_parse(mode="push_to_talk")
        self.assertEqual(transcript, "Kırmızı küpü al yeşil silindirin sağına koy")
        self.assertTrue(cmd["valid"])
        self.assertEqual(cmd["action"], "pick_and_place")
        self.assertEqual(cmd["manipulated_object"], "red_cube")
        self.assertEqual(cmd["reference_object"], "green_cylinder")
        self.assertEqual(cmd["relation"], "RIGHT")

        # VAD modunu da test et
        transcript, cmd = commander.listen_and_parse(mode="vad")
        self.assertEqual(transcript, "Kırmızı küpü al yeşil silindirin sağına koy")
        self.assertTrue(cmd["valid"])

    def test_unsure_transcript_must_be_confirmed(self):
        """Gürültüde Whisper geçerli bir komut uydurabilir; emin olmadığı metin onaysız komut olmaz."""
        sentence = "Kırmızı küpü al yeşil silindirin sağına koy"

        def parse(text, **confidence):
            stt = DummySTT(text)
            stt.transcribe = lambda audio, language="tr": {"text": text, "duration": 1.0, **confidence}
            return VoiceCommander(stt_engine=stt, recorder=DummyRecorder()).listen_and_parse()[1]

        self.assertTrue(parse(sentence, avg_logprob=-0.4, no_speech_prob=0.1)["valid"])
        for unsure in (dict(avg_logprob=-1.3, no_speech_prob=0.1), dict(avg_logprob=-0.4, no_speech_prob=0.9)):
            command = parse(sentence, **unsure)
            self.assertFalse(command["valid"])
            self.assertTrue(command["needs_confirmation"])
            self.assertIn(sentence, command["confirmation_prompt"])
            self.assertEqual(command["manipulated_object"], "red_cube")  # onaylanırsa aynı komut sürer
            self.assertTrue(apply_confirmation(command, True)["valid"])
        # Zaten anlaşılmayan söz onayla geçerli olmaz
        self.assertFalse(parse("bugün hava güzel", avg_logprob=-1.3, no_speech_prob=0.1).get("needs_confirmation"))

    def test_stt_error_propagation(self):
        """STT hatası olduğunda (örn. CUDA OOM) bu hatanın command nesnesine aktarıldığını doğrula."""
        class ErrorSTT:
            def transcribe(self, audio, language="tr"):
                return {"text": "", "error": "CUDA out of memory", "language": language}

        commander = VoiceCommander(stt_engine=ErrorSTT(), recorder=DummyRecorder())
        _, cmd = commander.process_audio(np.zeros(16000, dtype=np.float32))
        self.assertFalse(cmd["valid"])
        self.assertIn("STT Hatası", cmd["error"])
        self.assertIn("CUDA out of memory", cmd["error"])

    def test_interactive_loop_exit_with_turkish_casing(self):
        """BİTİR veya ÇIKIŞ gibi büyük harfli Türkçe kelimelerin döngüyü sonlandırdığını doğrula."""
        class ExitSTT:
            def transcribe(self, audio, language="tr"):
                return {"text": "BİTİR", "language": language}

        commander = VoiceCommander(stt_engine=ExitSTT(), recorder=DummyRecorder())
        # Eğer çıkmazsa sonsuz döngüye girer, doğruysa hemen döner
        commander.run_interactive_loop()

    def test_interactive_loop_confirmation(self):
        """needs_confirmation komutu kullanıcıya sorulmalı; cevaba göre valid güncellenmeli."""
        class SeqSTT:
            def __init__(self, texts):
                self.texts = list(texts)

            def transcribe(self, audio, language="tr"):
                return {"text": self.texts.pop(0), "language": language}

        for answer in (True, False):
            received, questions = [], []
            commander = VoiceCommander(
                stt_engine=SeqSTT(["mavo küpü kaldır", "bitir"]), recorder=DummyRecorder()
            )

            def confirm(q):
                questions.append(q)
                return answer

            commander.run_interactive_loop(callback=received.append, confirm_fn=confirm)
            self.assertEqual(questions, ["Mavi küp mü demek istediniz?"])
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0]["valid"], answer)
            self.assertEqual(received[0]["manipulated_object"], "blue_cube")
            self.assertEqual(received[0]["details"]["confirmed_by_user"], answer)


if __name__ == "__main__":
    unittest.main()
