"""WebRTC video transport for live inspection (aiortc). Transport only - the inspection is the open LiveSession.

  camera      browser getUserMedia() -> RTCPeerConnection (sends the camera track) -> aiortc here ->
              CameraTrack.recv(): newest browser frame -> LiveSession.process_av_frame() (POC2 LiveInspector: the AI
              worker takes only the newest frame, overlays are drawn from its latest result) -> the annotated frame
              goes back on the same peer connection. The video never waits for inference.
  video       a test video is read by the backend (exact file frames, native frame rate - the path verified against
              POC2) and its annotated frames are sent to the browser on a receive-only peer connection.

One peer at a time (one camera session); a stale peer (failed / no frames) is replaced, a live one in another
window is refused unless the caller takes over. Released on Stop, page exit (keepalive close request), connection
failure, a lasting disconnect, a camera that stops delivering frames, and when the live session closes.

Dependencies: aiortc (with av / aioice). Offline note: aioice gathers host candidates of the network adapters and
skips 127.0.0.1, so the PC needs one adapter with an IP address (any LAN / static IP; no internet or STUN server is
used - iceServers is empty).
"""
import asyncio
import fractions
import logging
import threading
import time

log = logging.getLogger("vision_platform.web.rtc")
DISCONNECT_GRACE_S = 8.0          # a 'disconnected' peer that does not recover within this time is closed
NO_FRAME_TIMEOUT_S = 10.0         # a connected camera that delivers no frame for this long is reported + closed
STALE_S = 3.0                     # a peer without a frame for this long may be replaced by a new offer


class RtcError(RuntimeError):
    pass


def network_status():
    """Can WebRTC connect on this PC right now? aioice (and the browser) only use the IP addresses of network adapters,
    never 127.0.0.1: with no LAN / Wi-Fi / loopback adapter address there is nothing to connect on."""
    try:
        from aioice.ice import get_host_addresses
        addrs = get_host_addresses(use_ipv4=True, use_ipv6=True)
    except Exception as e:                                   # pragma: no cover - aiortc missing
        return {"possible": False, "addresses": [], "reason": f"WebRTC unavailable: {e}"}
    return {"possible": bool(addrs), "addresses": addrs,
            "reason": "" if addrs else "no network adapter has an IP address (LAN cable unplugged / no network)"}


def available():
    try:
        import aiortc  # noqa: F401
        import av  # noqa: F401
        return True, None
    except Exception as e:                                   # pragma: no cover - environment dependent
        return False, f"WebRTC unavailable: {e} (install aiortc)"


class RtcHub:
    def __init__(self, live_hub):
        self.live = live_hub
        self.loop = None
        self._lock = threading.Lock()
        self.peer = None              # {"id","pc","kind","state","created","frames_in","frames_out","last_frame","error"}
        self._next = 0
        self.last_closed = None       # {"reason", "at", "kind"} of the last closed peer (shown to the page)

    # ---------------------------------------------------------------- event loop (own thread)
    def _ensure_loop(self):
        with self._lock:
            if self.loop is None:
                self.loop = asyncio.new_event_loop()
                threading.Thread(target=self.loop.run_forever, name="webrtc-loop", daemon=True).start()
        return self.loop

    def _run(self, coro, timeout=20):
        return asyncio.run_coroutine_threadsafe(coro, self._ensure_loop()).result(timeout)

    # ---------------------------------------------------------------- signalling
    def offer(self, sdp, typ, kind, takeover=False):
        ok, why = available()
        if not ok:
            raise RtcError(why)
        if kind not in ("camera", "video"):
            raise RtcError("kind must be camera or video")
        if self.live.session is None:
            raise RtcError("the inspection engine is not loaded - press Start again")
        return self._run(self._offer(sdp, typ, kind, takeover))

    async def _offer(self, sdp, typ, kind, takeover):
        from aiortc import RTCPeerConnection, RTCSessionDescription
        old = self.peer
        if old is not None:
            fresh = old["state"] in ("connecting", "connected", "new") and (
                time.monotonic() - (old["last_frame"] or old["created"])) < STALE_S
            if fresh and not takeover:
                raise RtcError("the camera is already streaming in another window - stop it there, or take over")
            await self._close(old, "replaced by a new connection")
        self._next += 1
        pid = self._next
        pc = RTCPeerConnection()
        info = {"id": pid, "pc": pc, "kind": kind, "state": "new", "created": time.monotonic(), "frames_in": 0,
                "frames_out": 0, "last_frame": None, "error": None}
        self.peer = info
        if kind == "camera":
            self.live.stop_source()                                  # the browser camera replaces a backend source
            self.live.claim("live")                                  # dataset capture gets a clear 'in use' error

        @pc.on("connectionstatechange")
        async def _state():
            info["state"] = pc.connectionState
            if pc.connectionState in ("failed", "closed"):
                await self._close(info, f"connection {pc.connectionState}")
            elif pc.connectionState == "disconnected":
                await asyncio.sleep(DISCONNECT_GRACE_S)
                if pc.connectionState == "disconnected":
                    await self._close(info, "connection lost")

        if kind == "camera":
            @pc.on("track")
            def _track(track):
                if track.kind == "video":
                    pc.addTrack(CameraTrack(self, track, info))
        else:
            pc.addTrack(BackendVideoTrack(self, info))
        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=typ))
            await pc.setLocalDescription(await pc.createAnswer())
        except Exception as e:
            await self._close(info, f"signalling failed: {e}")
            raise RtcError(f"WebRTC signalling failed: {e}") from e
        asyncio.ensure_future(self._watchdog(info))
        return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type, "peer_id": pid}

    async def _watchdog(self, info):
        """A camera peer that stops delivering frames is reported and closed (never a frozen 'live' picture)."""
        while self.peer is info:
            await asyncio.sleep(1.0)
            if info["kind"] != "camera" or info["state"] != "connected":
                continue
            ref = info["last_frame"] or info["created"]
            if time.monotonic() - ref > NO_FRAME_TIMEOUT_S:
                info["error"] = "the camera stopped delivering frames"
                await self._close(info, info["error"])

    async def _close(self, info, reason):
        if info is None:
            return
        if self.peer is info:
            self.peer = None
            self.last_closed = {"reason": reason, "at": time.time(), "kind": info["kind"], "error": info["error"]}
            if info["kind"] == "camera":
                self.live.release("live")
            log.info("webrtc peer %s (%s) closed: %s", info["id"], info["kind"], reason)
        try:
            await info["pc"].close()
        except Exception:                                          # already closed
            pass

    def close(self, reason="stopped"):
        if self.peer is None or self.loop is None:
            return
        try:
            self._run(self._close(self.peer, reason), timeout=10)
        except Exception as e:                                     # never block Stop / session close
            log.warning("webrtc close: %r", e)
            self.peer = None
            self.live.release("live")

    def state(self):
        info = self.peer
        if info is None:
            return {"active": False, "last_closed": self.last_closed}
        now = time.monotonic()
        return {"active": True, "kind": info["kind"], "connection": info["state"], "frames_in": info["frames_in"],
                "frames_out": info["frames_out"], "error": info["error"],
                "last_frame_age_s": None if info["last_frame"] is None else round(now - info["last_frame"], 2),
                "last_closed": self.last_closed}


def _media_track_base():
    from aiortc import MediaStreamTrack
    return MediaStreamTrack


class CameraTrack(_media_track_base() if available()[0] else object):
    """Browser camera frames in, annotated frames out - drops any backlog so the picture never lags behind."""
    kind = "video"

    def __init__(self, hub, source, info):
        super().__init__()
        self.hub, self.source, self.info = hub, source, info

    async def recv(self):
        frame = await self.source.recv()
        q = getattr(self.source, "_queue", None)                   # newest frame only (bounded latency)
        while q is not None and q.qsize() > 0:
            frame = await self.source.recv()
        self.info["frames_in"] += 1
        self.info["last_frame"] = time.monotonic()
        live = self.hub.live.session
        if live is None:
            return frame                                           # session closing: pass the picture through
        try:
            out = live.process_av_frame(frame)
        except Exception as e:                                     # an overlay failure must not stop the camera
            self.info["error"] = f"frame processing failed: {e!r}"
            return frame
        self.info["frames_out"] += 1
        return out


class BackendVideoTrack(_media_track_base() if available()[0] else object):
    """The backend test-video source's annotated frames, newest first, to a receive-only browser peer."""
    kind = "video"

    def __init__(self, hub, info):
        super().__init__()
        self.hub, self.info = hub, info
        self._last, self._t0 = -1, None

    async def recv(self):
        import av
        while True:
            seq, img = self.hub.live.latest_frame()
            if img is not None and seq != self._last:
                break
            await asyncio.sleep(0.01)
        self._last = seq
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
        out = av.VideoFrame.from_ndarray(img, format="bgr24")
        out.pts = int((now - self._t0) * 90000)
        out.time_base = fractions.Fraction(1, 90000)
        self.info["frames_out"] += 1
        self.info["last_frame"] = now
        return out
