"""A server that cannot be reached is reported with the server address and what to check."""

from unittest import mock

import pyarrow as pa
import pytest
import requests

import graphistry
from graphistry import ArrowUploader
from graphistry.ArrowFileUploader import ArrowFileUploader
from graphistry.exceptions import ServerConnectionError
from graphistry.pygraphistry import PyGraphistry
from graphistry.utils.requests import explain_connection_error

SERVER = "https://graphistry.example.invalid"
CAUSE = "HTTPSConnectionPool(host='graphistry.example.invalid', port=443): Max retries exceeded"


def _unreachable():
    return requests.exceptions.ConnectionError(CAUSE)


def _uploader():
    return ArrowUploader(server_base_path=SERVER, token="tok", dataset_id="ds")


def _table():
    return pa.table({"s": [0, 1], "d": [1, 0]})


CALLS = [
    ("post", lambda: _uploader().login(username="u", password="p")),
    ("get", lambda: _uploader().pkey_login("id", "secret")),
    ("post", lambda: _uploader().sso_login()),
    ("get", lambda: _uploader().sso_get_token("state")),
    ("post", lambda: _uploader().refresh()),
    ("post", lambda: _uploader().verify()),
    ("post", lambda: _uploader().create_dataset({})),
    ("post", lambda: _uploader().post_share_link("ds")),
    ("post", lambda: _uploader().post_arrow_generic("api/v2/upload/datasets/ds/edges/arrow", "tok", _table())),
    ("post", lambda: ArrowFileUploader(_uploader()).create_file()),
]
CALL_IDS = [
    "login", "pkey_login", "sso_login", "sso_get_token", "refresh", "verify",
    "create_dataset", "post_share_link", "post_arrow_generic", "create_file",
]


@pytest.mark.parametrize("method,call", CALLS, ids=CALL_IDS)
def test_unreachable_server_raises_server_connection_error(method, call):
    cause = _unreachable()
    with mock.patch("requests." + method, side_effect=cause):
        with pytest.raises(ServerConnectionError) as exc_info:
            call()

    err = exc_info.value
    assert err.server == SERVER
    assert err.original_error is cause
    assert err.__cause__ is cause
    message = str(err)
    assert "Could not connect to the Graphistry server at " + SERVER in message
    assert "graphistry.register()" in message
    assert CAUSE in message


def test_server_connection_error_is_still_a_requests_connection_error():
    with mock.patch("requests.post", side_effect=_unreachable()):
        with pytest.raises(requests.exceptions.ConnectionError):
            _uploader().login(username="u", password="p")


def test_post_file_reports_unreachable_server(tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text("s,d\n0,1\n")
    with mock.patch("requests.post", side_effect=_unreachable()):
        with pytest.raises(ServerConnectionError):
            _uploader().post_file(str(path))


@pytest.mark.parametrize("exn", [requests.exceptions.ReadTimeout("slow"), ValueError("other")])
def test_other_request_errors_are_not_rewritten(exn):
    with mock.patch("requests.post", side_effect=exn):
        with pytest.raises(type(exn)) as exc_info:
            _uploader().login(username="u", password="p")
    assert exc_info.value is exn


def test_server_connection_error_is_not_wrapped_twice():
    first = ServerConnectionError(SERVER, _unreachable())
    with pytest.raises(ServerConnectionError) as exc_info:
        with explain_connection_error("https://other.example.invalid"):
            raise first
    assert exc_info.value is first


def test_register_reports_unreachable_server():
    client = PyGraphistry.client()
    with mock.patch("requests.post", side_effect=_unreachable()):
        with pytest.raises(ServerConnectionError) as exc_info:
            client.register(
                api=3, protocol="https", server="graphistry.example.invalid",
                username="u", password="p",
            )
    assert exc_info.value.server == SERVER


def test_exported_from_package_exceptions():
    assert graphistry.exceptions.ServerConnectionError is ServerConnectionError
