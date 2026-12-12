from __future__ import annotations

import ipaddress
import socket
import threading
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


class BrowserController:
    def __init__(self):
        self._lock = threading.RLock()
        self._playwright = None
        self._browser = None
        self._page = None

    @staticmethod
    def _public_url(url: str) -> str:
        value = url.strip()
        if not value.startswith(("https://", "http://")):
            value = "https://" + value
        parsed = urlparse(value)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("http 또는 https 웹사이트 주소만 사용할 수 있습니다.")
        host = parsed.hostname.lower()
        if host in ("localhost",) or host.endswith(".localhost") or host.endswith(".local"):
            raise ValueError("로컬 네트워크 주소는 열 수 없습니다.")
        try:
            addresses = {item[4][0] for item in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)}
        except OSError as exc:
            raise ValueError("웹사이트 주소를 확인할 수 없습니다.") from exc
        for address in addresses:
            ip = ipaddress.ip_address(address)
            if not ip.is_global:
                raise ValueError("공개 인터넷 주소만 열 수 있습니다.")
        return value

    @staticmethod
    def _guard_request(route):
        try:
            parsed = urlparse(route.request.url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                route.abort()
                return
            host = parsed.hostname.lower()
            if host == "localhost" or host.endswith((".localhost", ".local")):
                route.abort()
                return
            addresses = {item[4][0] for item in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)}
            if any(not ipaddress.ip_address(address).is_global for address in addresses):
                route.abort()
                return
            route.continue_()
        except Exception:
            route.abort()

    def start(self, url: str):
        safe_url = self._public_url(url)
        with self._lock:
            self.stop()
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(headless=False)
            context = self._browser.new_context()
            context.route("**/*", self._guard_request)
            self._page = context.new_page()
            self._page.set_default_timeout(10000)
            self._page.goto(safe_url, wait_until="domcontentloaded")
            return self.status()

    def status(self):
        with self._lock:
            if self._page is None:
                return {"running": False, "url": "", "title": ""}
            return {"running": True, "url": self._page.url, "title": self._page.title()}

    def action(self, action: str, selector: str = "", text: str = "", x: int = 0, y: int = 0, delta_y: int = 500, target: str = ""):
        with self._lock:
            if self._page is None:
                raise RuntimeError("먼저 브라우저를 시작해 주세요.")
            page = self._page
            if action == "click":
                page.locator(selector).first.click()
            elif action == "double_click":
                page.locator(selector).first.dblclick()
            elif action == "right_click":
                page.locator(selector).first.click(button="right")
            elif action == "fill":
                page.locator(selector).first.fill(text)
            elif action == "press":
                page.locator(selector).first.press(text)
            elif action == "scroll":
                page.mouse.wheel(0, max(-3000, min(3000, delta_y)))
            elif action == "move":
                page.mouse.move(max(0, min(10000, x)), max(0, min(10000, y)))
            elif action == "drag":
                if not selector or not target:
                    raise ValueError("드래그에는 시작 요소와 도착 요소가 필요합니다.")
                page.locator(selector).first.drag_to(page.locator(target).first)
            elif action == "back":
                page.go_back(wait_until="domcontentloaded")
            elif action == "forward":
                page.go_forward(wait_until="domcontentloaded")
            elif action == "reload":
                page.reload(wait_until="domcontentloaded")
            else:
                raise ValueError("지원하지 않는 브라우저 동작입니다.")
            return self.status()

    def stop(self):
        with self._lock:
            if self._browser is not None:
                self._browser.close()
            if self._playwright is not None:
                self._playwright.stop()
            self._page = None
            self._browser = None
            self._playwright = None
            return {"running": False, "url": "", "title": ""}


browser_controller = BrowserController()
