"""Verifica autoplay único y player estable sin navegador."""

from app import build_audio_player_html


message_id = "turn-7-assistant"
fresh = build_audio_player_html(b"RIFFtest", "audio/wav", message_id, autoplay=True)
history = build_audio_player_html(b"RIFFtest", "audio/wav", message_id, autoplay=False)

assert f'audio-giana-{message_id}' in fresh
assert f'audio-giana-{message_id}' in history
assert " autoplay" in fresh
assert ".play()" in fresh
assert " autoplay" not in history
assert ".play()" not in history
assert "setComponentValue" not in fresh
assert "setComponentValue" not in history

print("stable_player_id=PASS")
print("fresh_autoplay_once=PASS")
print("history_autoplay_disabled=PASS")
print("playback_events_python_free=PASS")
