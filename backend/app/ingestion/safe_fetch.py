"""
Fetches a public web page without letting the caller reach private addresses
(SSRF). Every host must resolve to public addresses, the connection goes to
the address that was checked, redirects are checked hop by hop, and size and
time are capped. DocAnswer's src/webpages.py is the maintained version.
"""
import ipaddress
import re
import socket
import ssl
import time
from typing import Tuple
from urllib.parse import urljoin, urlsplit, urlunsplit

import certifi
import urllib3

ALLOWED_PORTS = {80, 443}
MAX_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 4
MAX_SECONDS = 20
USER_AGENT = "AdvancedRAGChatbot/1.0"

_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class FetchError(ValueError):
    """The page can't be fetched. The message is safe to show to the user."""


def is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6:
        # IPv6 forms that carry an IPv4 address are judged by that address.
        embedded = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if embedded is None and ip in _NAT64:
            embedded = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
        ip = embedded or ip
    return ip.is_global and not ip.is_multicast


def _get(url: str):
    if re.search(r"[\x00-\x20\x7f\\]", url):
        raise FetchError("Please enter a valid http or https URL.")
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").encode("ascii").decode()
        port = parts.port if parts.port is not None else (443 if parts.scheme == "https" else 80)
    except ValueError:
        raise FetchError("Please enter a valid http or https URL.") from None
    if parts.scheme not in ("http", "https") or not host or "@" in parts.netloc or port not in ALLOWED_PORTS:
        raise FetchError("Please enter a valid http or https URL on a standard port.")
    try:
        addresses = [i[4][0] for i in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    except (OSError, UnicodeError):
        raise FetchError("That address could not be found.") from None
    if not addresses or not all(is_public_address(a) for a in addresses):
        raise FetchError("That address is not a public website.")

    timeout = urllib3.Timeout(connect=5, read=10)
    if parts.scheme == "https":
        pool = urllib3.HTTPSConnectionPool(
            addresses[0], port, timeout=timeout, server_hostname=host, assert_hostname=host,
            ssl_context=ssl.create_default_context(cafile=certifi.where()),
        )
    else:
        pool = urllib3.HTTPConnectionPool(addresses[0], port, timeout=timeout)
    return pool.urlopen(
        "GET", urlunsplit(("", "", parts.path or "/", parts.query, "")),
        headers={"Host": parts.netloc, "User-Agent": USER_AGENT, "Accept": "text/html",
                 "Accept-Encoding": "identity"},
        redirect=False, retries=False, preload_content=False, assert_same_host=False,
    )


def fetch_html(url: str) -> Tuple[str, bytes]:
    """Return (final_url, html_bytes), or raise FetchError."""
    deadline = time.monotonic() + MAX_SECONDS
    url = url.strip()
    try:
        for _ in range(MAX_REDIRECTS + 1):
            response = _get(url)
            try:
                if response.status in (301, 302, 303, 307, 308) and response.headers.get("Location"):
                    url = urljoin(url, response.headers["Location"])
                    continue
                if response.status != 200:
                    raise FetchError(f"The website answered with status {response.status}.")
                if "text/html" not in response.headers.get("Content-Type", "").lower():
                    raise FetchError("That URL is not a web page (HTML).")
                body = bytearray()
                for block in response.stream(65536):
                    body += block
                    if len(body) > MAX_BYTES or time.monotonic() > deadline:
                        raise FetchError("The page is too large or too slow to load.")
                return url, bytes(body)
            finally:
                response.close()
    except (urllib3.exceptions.HTTPError, OSError):
        raise FetchError("The website could not be reached.") from None
    raise FetchError("The website redirected too many times.")
