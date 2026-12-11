import http.client
import io
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest


DEFAULT_MODELS_PATH = Path("/media/nvme/llima/models")
DEFAULT_TEXT_MODEL = "Qwen2.5-0.5B-Instruct-Autoround-a16w4"
DEFAULT_REASONING_QWEN_MODEL = "Qwen3-0.6B-Autoround-a16w4"
DEFAULT_REASONING_GEMMA_MODEL = "Gemma-4-E2B-it-TextOnly-GPTQ-a16w4"
HOST = "127.0.0.1"
PORT = 9998
QUERY = "What is the capital of Germany? Answer in one sentence."
REASONING_QUERY = "Solve x + 7 = 12. Think briefly, then give x."
REASONING_MARKERS = ("<think>", "</think>", "<|channel>", "<channel|>")
TOOL_MARKERS = ("<tool_call>", "</tool_call>", "<|tool_call>", "<tool_call|>")
TOOL_QUERY = (
    "You must call get_temperature exactly once to check the temperature in "
    "Berlin. Do not answer from memory."
)
TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "get_temperature",
        "description": "Get the current outside temperature for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
            },
            "required": ["city"],
        },
    },
}


def _text_model_name() -> str:
    return _model_name("SIMA_TEST_LLIMA_TEXT_MODEL", DEFAULT_TEXT_MODEL)


def _model_name(env_name: str, default: str) -> str:
    model_name = os.environ.get(env_name, default)
    assert model_name
    assert "/" not in model_name
    assert ".." not in model_name
    return model_name


def _wait_for_server(process: subprocess.Popen[str], timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = process.stdout.read() if process.stdout is not None else ""
            raise AssertionError(f"llima web exited before accepting requests:\n{output}")
        try:
            with socket.create_connection((HOST, PORT), timeout=0.25):
                return
        except OSError:
            time.sleep(0.1)
    raise AssertionError(
        f"llima web did not start listening within {timeout:g} seconds"
    )


@contextmanager
def _running_web_server(tmp_path, model_name: str | None = None):
    models_path = Path(os.environ.get("LLIMA_MODELS_PATH", DEFAULT_MODELS_PATH))
    model_name = model_name or _text_model_name()
    assert (models_path / model_name / "devkit" / "vlm_config.json").is_file()

    llima = shutil.which("llima")
    assert llima is not None, "installed llima executable was not found"
    assert Path(llima).resolve().is_relative_to("/usr")

    env = os.environ.copy()
    env["LLIMA_MODELS_PATH"] = str(models_path)
    process = subprocess.Popen(
        [llima, "run", model_name, "--mode", "web"],
        cwd=tmp_path,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output = ""
    try:
        _wait_for_server(process, timeout=60)
        yield
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            remaining, _ = process.communicate(timeout=30)
            output += remaining
        except subprocess.TimeoutExpired:
            process.kill()
            remaining, _ = process.communicate(timeout=10)
            output += remaining
            raise AssertionError(f"llima web did not stop after SIGINT:\n{output}")
        assert process.returncode == 0, output


def _post(path: str, body: bytes, timeout: float = 180):
    connection = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        connection.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def _chat_body(*, stream: bool, query: str = QUERY) -> bytes:
    return json.dumps(
        {
            "model": "runtime-test",
            "stream": stream,
            "messages": [{"role": "user", "content": query}],
        }
    ).encode()


def _reconstruct_openai_stream(body: bytes) -> tuple[str, bool]:
    content = []
    saw_done = False
    for line in body.decode().splitlines():
        if not line.startswith("data: "):
            continue
        payload = line.removeprefix("data: ")
        if payload == "[DONE]":
            saw_done = True
            continue
        chunk = json.loads(payload)
        delta = chunk["choices"][0]["delta"]
        if delta.get("content"):
            content.append(delta["content"])
    return "".join(content), saw_done


def _reasoning_chat_body(
    model_name: str,
    *,
    stream: bool,
    enable_thinking: bool | None = None,
    chat_template_thinking: bool | None = None,
) -> bytes:
    payload = {
        "model": model_name,
        "stream": stream,
        "messages": [{"role": "user", "content": REASONING_QUERY}],
    }
    if enable_thinking is not None:
        payload["enable_thinking"] = enable_thinking
    if chat_template_thinking is not None:
        payload["chat_template_kwargs"] = {
            "enable_thinking": chat_template_thinking,
        }
    return json.dumps(payload).encode()


def _reasoning_tool_chat_body(model_name: str) -> bytes:
    return json.dumps(
        {
            "model": model_name,
            "stream": False,
            "enable_thinking": True,
            "messages": [{"role": "user", "content": TOOL_QUERY}],
            "tools": [TOOL_DEFINITION],
            "tool_choice": "auto",
        }
    ).encode()


def _assert_separated_reasoning(reasoning: str, content: str) -> None:
    assert reasoning.strip(), "reasoning output is empty"
    assert content.strip(), "final content is empty"
    assert "5" in content
    combined = reasoning + content
    for marker in REASONING_MARKERS:
        assert marker not in combined


def _reconstruct_openai_reasoning_stream(body: bytes) -> tuple[str, str, bool]:
    reasoning = []
    content = []
    saw_content = False
    saw_done = False
    for line in body.decode().splitlines():
        if not line.startswith("data: "):
            continue
        payload = line.removeprefix("data: ")
        if payload == "[DONE]":
            saw_done = True
            continue
        delta = json.loads(payload)["choices"][0]["delta"]
        if delta.get("reasoning_content"):
            assert not saw_content, "reasoning arrived after final content"
            reasoning.append(delta["reasoning_content"])
        if delta.get("content"):
            saw_content = True
            content.append(delta["content"])
    return "".join(reasoning), "".join(content), saw_done


def test_zonos_speech_web(tmp_path):
    path = os.environ.get("SIMA_TEST_ZONOS_MODEL")
    if not path:
        pytest.skip("Set SIMA_TEST_ZONOS_MODEL to a deployed speech model")
    base = {"model": "zonos3-mini", "voice": "Liesel", "input": "Good morning.", "seed": 42}

    def speech(**options):
        return _post("/v1/audio/speech", json.dumps(base | options).encode())

    with _running_web_server(tmp_path, str(Path(path).resolve())):
        assert _post("/v1/chat/completions", _chat_body(stream=False))[0] == 503
        for options in ({"voice": "missing", "response_format": "pcm"},
                        {"zonos": {"emotion": 1}}, {"zonos": {"loudness": "soft"}},
                        {"input": ""}, {"response_format": "mp3"}):
            status, _, body = speech(**options)
            assert status == 400 and json.loads(body)["error"]["message"]

        # This prompt fits the context but leaves too few rows for a complete audio frame.
        for response_format in ("wav", "pcm"):
            status, _, body = speech(input=" hello" * 499, response_format=response_format)
            assert status == 400 and json.loads(body)["error"]["message"]

        status, headers, body = speech()
        assert status == 200 and headers["Content-Type"] == "audio/wav"
        with wave.open(io.BytesIO(body)) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (44100, 1, 2)
            frames = wav.getnframes()
            wav_pcm = wav.readframes(frames)
            assert frames > 0 and len(wav_pcm) == 2 * frames

        status, headers, pcm = speech(response_format="pcm")
        assert status == 200 and headers["Transfer-Encoding"] == "chunked"
        assert len(pcm) % 2 == 0 and abs(len(pcm) / 2 - frames * 24000 / 44100) <= 1

        # Compare the streamed and synchronous waveforms over matching 1/300-second
        # windows. Averaging limits the effect of the 24 kHz resampling filter.
        def window_means(data, width):
            samples = memoryview(data).cast("h")
            return [sum(samples[i:i + width]) / width for i in range(0, len(samples) - width + 1, width)]

        reference = window_means(wav_pcm, 147)
        streamed = window_means(pcm, 80)
        squared_error = sum((a - b) ** 2 for a, b in zip(reference, streamed))
        assert squared_error < 0.01 * sum(a * a for a in reference)

        assert speech(voice="Jett", zonos={"speaking_rate": 14, "loudness": -20, "fmax": 16000})[0] == 200
        assert speech()[2] == body

        paragraph = (
            "Before you leave the office, please close the windows in the meeting room and switch off the lights. "
            "Place the blue folder on the reception desk so the morning team can find it. "
            "If the front door is locked, use the side entrance near the garden. "
            "The final delivery code is orange seven."
        )
        status, _, long_body = speech(input=paragraph)
        assert status == 200
        with wave.open(io.BytesIO(long_body)) as wav:
            # The former 256-row HTTP limit cut off the final two words at 735,000 samples.
            assert wav.getnframes() > 735_000


def test_openai_http_protocol_and_recovery(tmp_path):
    assert platform.machine() == "aarch64", "runtime tests require an ARM64 DevKit"

    with _running_web_server(tmp_path):
        malformed_status, _, malformed_body = _post("/v1/chat/completions", b"{")
        assert malformed_status in {400, 500}
        assert json.loads(malformed_body)["error"]

        status, headers, body = _post(
            "/v1/chat/completions", _chat_body(stream=False)
        )
        response = json.loads(body)
        assert status == 200, response
        assert headers["Content-Type"].startswith("application/json")
        assert response["object"] == "chat.completion"
        assert response["choices"][0]["finish_reason"] == "stop"
        assert "capital of Germany is Berlin" in response["choices"][0]["message"]["content"]

        status, headers, body = _post(
            "/v1/chat/completions", _chat_body(stream=True)
        )
        reconstructed, saw_done = _reconstruct_openai_stream(body)
        assert status == 200, body.decode()
        assert headers["Content-Type"].startswith("text/event-stream")
        assert saw_done
        assert "capital of Germany is Berlin" in reconstructed


def test_stop_interrupts_active_http_inference(tmp_path):
    assert platform.machine() == "aarch64", "runtime tests require an ARM64 DevKit"
    first_content = threading.Event()
    stream_finished = threading.Event()
    stream_errors = []
    terminal_events = []

    def consume_long_stream():
        connection = http.client.HTTPConnection(HOST, PORT, timeout=180)
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                body=_chat_body(
                    stream=True,
                    query="Count upward from 1 to 1000, writing every number.",
                ),
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            assert response.status == 200
            while line := response.readline():
                if not line.startswith(b"data: "):
                    continue
                payload = line.removeprefix(b"data: ").strip()
                if payload == b"[DONE]":
                    terminal_events.append("[DONE]")
                    break
                chunk = json.loads(payload)
                if "error" in chunk:
                    terminal_events.append(chunk["error"]["type"])
                    continue
                if chunk["choices"][0]["delta"].get("content"):
                    first_content.set()
        except BaseException as exc:
            stream_errors.append(exc)
        finally:
            connection.close()
            stream_finished.set()

    with _running_web_server(tmp_path):
        consumer = threading.Thread(target=consume_long_stream, daemon=True)
        consumer.start()
        assert first_content.wait(timeout=30), "stream produced no content before timeout"

        stop_started = time.monotonic()
        status, _, _ = _post("/stop", b"{}", timeout=30)
        assert status == 200
        assert stream_finished.wait(timeout=30), "stream remained active after /stop"
        assert time.monotonic() - stop_started < 30
        consumer.join(timeout=1)
        assert not consumer.is_alive()
        assert not stream_errors
        assert terminal_events == ["request_cancelled", "[DONE]"]

        status, _, body = _post("/v1/chat/completions", _chat_body(stream=False))
        assert status == 200, body.decode()
        assert "capital of Germany is Berlin" in json.loads(body)["choices"][0]["message"]["content"]


def test_stop_interrupts_nonstreaming_http_inference(tmp_path):
    query = "Count upward from 1 to 1000, writing every number."
    chat_body = _chat_body(stream=False, query=query)
    generate_body = json.dumps({"model": "runtime-test", "stream": False, "prompt": query}).encode()
    with _running_web_server(tmp_path), ThreadPoolExecutor(max_workers=1) as executor:
        for path, body in (
            ("/v1/chat/completions", chat_body),
            ("/api/chat", chat_body),
            ("/api/generate", generate_body),
        ):
            request = executor.submit(_post, path, body, 30)
            deadline = time.monotonic() + 30
            while not request.done() and time.monotonic() < deadline:
                # The non-streaming response has no event to signal request admission.
                assert _post("/stop", b"{}", timeout=5)[0] == 200
                time.sleep(0.05)
            status, _, response = request.result(timeout=1)
            result = json.loads(response)
            if path == "/v1/chat/completions":
                assert status == 409, response
                assert result["error"]["type"] == "request_cancelled"
            else:
                assert status == 200, response
                assert result["done"] is True
                assert result["finish_reason"] == "interrupted"
                text = result["message"]["content"] if path == "/api/chat" else result["response"]
                assert text == ""


@pytest.mark.parametrize(
    ("model_env", "default_model"),
    (
        ("SIMA_TEST_LLIMA_REASONING_QWEN_MODEL", DEFAULT_REASONING_QWEN_MODEL),
        ("SIMA_TEST_LLIMA_REASONING_GEMMA_MODEL", DEFAULT_REASONING_GEMMA_MODEL),
    ),
    ids=("qwen3", "gemma4"),
)
def test_reasoning_http_protocols(tmp_path, model_env, default_model):
    assert platform.machine() == "aarch64", "runtime tests require an ARM64 DevKit"
    model_name = _model_name(model_env, default_model)

    with _running_web_server(tmp_path, model_name):
        status, _, body = _post(
            "/v1/chat/completions",
            _reasoning_chat_body(model_name, stream=False, enable_thinking=True),
        )
        response = json.loads(body)
        assert status == 200, response
        message = response["choices"][0]["message"]
        assert "thinking" not in message
        _assert_separated_reasoning(
            message["reasoning_content"], message["content"]
        )

        status, _, body = _post(
            "/v1/chat/completions", _reasoning_tool_chat_body(model_name)
        )
        response = json.loads(body)
        assert status == 200, response
        choice = response["choices"][0]
        message = choice["message"]
        assert choice["finish_reason"] == "tool_calls"
        assert message["reasoning_content"].strip()
        assert message["content"] is None
        assert len(message["tool_calls"]) == 1
        tool_call = message["tool_calls"][0]
        assert tool_call["type"] == "function"
        assert tool_call["function"]["name"] == "get_temperature"
        arguments = json.loads(tool_call["function"]["arguments"])
        assert arguments == {"city": "Berlin"}
        response_text = body.decode()
        for marker in (*REASONING_MARKERS, *TOOL_MARKERS):
            assert marker not in response_text

        status, headers, body = _post(
            "/v1/chat/completions",
            _reasoning_chat_body(
                model_name,
                stream=True,
                chat_template_thinking=True,
            ),
        )
        reasoning, content, saw_done = _reconstruct_openai_reasoning_stream(body)
        assert status == 200, body.decode()
        assert headers["Content-Type"].startswith("text/event-stream")
        assert saw_done
        _assert_separated_reasoning(reasoning, content)

        status, _, body = _post(
            "/api/chat",
            json.dumps(
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": REASONING_QUERY}],
                    "think": True,
                    "stream": False,
                }
            ).encode(),
        )
        response = json.loads(body)
        assert status == 200, response
        message = response["message"]
        assert "reasoning_content" not in message
        _assert_separated_reasoning(message["thinking"], message["content"])

        status, _, body = _post(
            "/api/generate",
            json.dumps(
                {
                    "model": model_name,
                    "prompt": REASONING_QUERY,
                    "think": True,
                    "stream": False,
                }
            ).encode(),
        )
        response = json.loads(body)
        assert status == 200, response
        _assert_separated_reasoning(response["thinking"], response["response"])

        status, _, body = _post(
            "/v1/chat/completions",
            _reasoning_chat_body(model_name, stream=False, enable_thinking=False),
        )
        response = json.loads(body)
        assert status == 200, response
        message = response["choices"][0]["message"]
        assert "reasoning_content" not in message
        assert message["content"].strip()
        assert "5" in message["content"]
        for marker in REASONING_MARKERS:
            assert marker not in message["content"]
