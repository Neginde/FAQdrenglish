"""StreamBuffer tests."""

from app.domain.streaming import StreamBuffer, StreamBufferConfig, find_safe_split


def test_find_safe_split_prefers_punctuation():
    assert find_safe_split("hello world. Next") == 13  # after "."
    # after the space (boundary includes space → index is 5 or 6; both are safe)
    assert find_safe_split("hello world") >= 5


def test_stream_buffer_full_reconstruction():
    cfg = StreamBufferConfig(
        buffer_size=5, min_first_emit_chars=10, min_first_emit_wait=0.01
    )
    buf = StreamBuffer(cfg)
    tokens = ["Hello ", "world. ", "This is ", "a test.", " End."]
    out = []
    for t in tokens:
        out.extend(buf.feed(t))
    out.extend(buf.flush())
    assert "".join(out) == "Hello world. This is a test. End."
    assert buf.produced is True


def test_stream_buffer_empty():
    buf = StreamBuffer()
    assert buf.flush() == []
    assert buf.produced is False
