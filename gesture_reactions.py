"""Gesture Reactions: macOS-style video-call reactions for Windows.

Reads your webcam, watches for hand signs with MediaPipe, plays a full-screen
effect when it sees one, and sends the result to a virtual camera that Zoom,
Teams, Meet, Discord etc. can select as "OBS Virtual Camera".

WhatsApp calls only list Media Foundation cameras, which OBS Virtual Camera
isn't, so for WhatsApp use --whatsapp: it opens a clean output window that OBS
captures and passes on as "DroidCam Video" (see README.md).

    python gesture_reactions.py               # webcam 0 -> virtual camera + preview
    python gesture_reactions.py --camera 1    # pick a different webcam
    python gesture_reactions.py --no-virtual-cam   # preview window only
    python gesture_reactions.py --whatsapp    # clean output window for OBS + DroidCam
    python gesture_reactions.py --list-cameras     # which camera index is which
    python gesture_reactions.py --virtual-device /dev/video2   # Linux: which v4l2loopback device

Keys in the preview window:
    1-8   fire a reaction by hand (see REACTION_KEYS)
    g     pause / resume gesture detection
    l     show / hide hand landmarks in the preview
    q/Esc quit (closing the window with its X also quits)
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
import urllib.request

# Media Foundation otherwise takes several seconds to open some webcams.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402
import numpy as np

from effects import EffectPlayer
from gestures import ALL_REACTIONS, ReactionTrigger, classify_frame

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")

OUTPUT_WINDOW = "Gesture Reactions Output"
PREVIEW_WINDOW = "Gesture Reactions (preview, mirrored)"
BACKENDS = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}
BLACK_MEAN = 3.0       # a frame darker than this on average counts as black
WARMUP_SECONDS = 1.5   # how long a camera gets to deliver a non-black frame
READ_GRACE_SECONDS = 2.0  # how long the camera may stop delivering frames before we give up
DOWNLOAD_TIMEOUT = 30.0   # seconds the model server may go silent before the download gives up
WHATSAPP_STEPS = """\
WhatsApp mode: the "Gesture Reactions Output" window is what the other person sees.
  1. Keep that window open (not minimised). Quit WhatsApp from the tray first if it's running.
  2. In OBS: Window Capture of '[python.exe]: Gesture Reactions Output', then Ctrl+F
     (OBS video 1280x720, 30 FPS). Check the OBS preview shows you.
  3. In OBS: Tools > DroidCam Virtual Output (ticked). Not 'Start Virtual Camera'. Keep OBS open.
  4. Open WhatsApp, start the call, and pick 'DroidCam Video' with the arrow next to the camera button.
  5. Press 1 in the Output window to test.
Needs the DroidCam Client and its OBS plugin: see 'DroidCam Client and OBS setup' in README.md."""
REACTION_KEYS = {ord(str(i + 1)): name for i, name in enumerate(ALL_REACTIONS)}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def download(url: str, dest: str, timeout: float = DOWNLOAD_TIMEOUT) -> None:
    """Save url to dest. urlretrieve() has no timeout, so a connection that stalled on the first
    run (captive Wi-Fi, a flaky proxy) sat at "Downloading..." forever instead of failing with
    require_model()'s message. A stall now raises TimeoutError, an OSError, after `timeout`.

    A connection the server closes early does not raise on its own: urllib just returns fewer
    bytes. So the size is checked against Content-Length, and a short file raises OSError
    instead of being saved as a broken model that fails on every later run."""
    with urllib.request.urlopen(url, timeout=timeout) as response, open(dest, "wb") as out:
        shutil.copyfileobj(response, out)
        headers = getattr(response, "headers", None)
        expected = headers.get("Content-Length") if headers is not None else None
        if expected is not None and expected.isdigit() and out.tell() != int(expected):
            raise OSError(f"download cut off after {out.tell()} of {expected} bytes")


def ensure_model(path: str = MODEL_PATH, url: str = MODEL_URL) -> str:
    """Download the hand model once. It goes to a temporary file first, so a
    download cut off halfway can't leave a broken model that fails every run."""
    if not os.path.exists(path):
        print("Downloading hand tracking model (~8 MB)...")
        partial = path + ".part"
        try:
            download(url, partial)
            os.replace(partial, path)
        finally:
            if os.path.exists(partial):
                os.remove(partial)
    return path


def require_model(path: str = MODEL_PATH, url: str = MODEL_URL) -> str:
    """ensure_model(), but a failed download ends the run with a short message saying what
    to do, instead of a urllib traceback. main() calls it before opening the camera, so an
    offline first run no longer starts the webcam and virtual camera only to crash."""
    try:
        return ensure_model(path, url)
    except OSError as e:  # URLError, HTTPError, timeouts and disk errors are all OSErrors
        sys.exit(
            f"Could not download the hand tracking model ({e}).\n"
            f"Check your internet connection and run again, or download\n  {url}\n"
            f"yourself and save it as\n  {path}"
        )


def make_detector():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ensure_model()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    def detect(frame_bgr: np.ndarray, ts_ms: int):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return detector.detect_for_video(image, ts_ms).hand_landmarks

    detect.close = detector.close
    return detect


def is_black(frame, threshold: float = BLACK_MEAN) -> bool:
    """True for a missing/empty frame or one that is (almost) pure black."""
    return frame is None or frame.size == 0 or float(frame.mean()) < threshold


def backend_order(choice: str = "auto") -> list[tuple[str, int]]:
    if choice != "auto":
        return [(choice, BACKENDS[choice])]
    if sys.platform == "win32":
        # DirectShow can open a webcam that another app (e.g. OBS) holds and
        # then deliver only black frames, so try Media Foundation first.
        return [("msmf", cv2.CAP_MSMF), ("dshow", cv2.CAP_DSHOW)]
    return [("any", cv2.CAP_ANY)]


def warm_up(cap, seconds: float | None = None):
    """Read frames until one isn't black or time runs out. Returns the last frame read."""
    frame = None
    deadline = time.monotonic() + (WARMUP_SECONDS if seconds is None else seconds)
    while time.monotonic() < deadline:
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            if not is_black(frame):
                break
        else:
            time.sleep(0.05)
    return frame


def read_frame(cap, seconds: float = READ_GRACE_SECONDS):
    """The next frame, or None once the camera has failed for this long. One failed read
    used to end the program without a word, though webcams drop single frames (USB hiccups,
    another app grabbing the camera for a moment) and recover."""
    deadline = time.monotonic() + seconds
    while True:
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.02)


def try_backend(index: int, api: int, width: int, height: int, fps: int, seconds: float | None = None):
    """Open one camera index with one backend. Returns (cap or None, last frame or None)."""
    cap = cv2.VideoCapture(index, api)
    if not cap.isOpened():
        cap.release()
        return None, None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap, warm_up(cap, seconds)


def open_camera(source: str, width: int, height: int, fps: int, backend: str = "auto"):
    """Returns (cap, first frame). Numeric sources try each backend until one gives a picture."""
    if not source.isdigit():
        cap = cv2.VideoCapture(source)  # a video file, handy for testing
        if not cap.isOpened():
            sys.exit(f"Could not open video '{source}'.")
        ok, frame = cap.read()
        if not ok:
            sys.exit("Video opened but returned no frames.")
        return cap, frame

    black_backend = None
    for name, api in backend_order(backend):
        cap, frame = try_backend(int(source), api, width, height, fps)
        if cap is None:
            print(f"Camera {source} ({name}): could not open.")
            continue
        if frame is None:
            print(f"Camera {source} ({name}): opened but returned no frames.")
        elif is_black(frame):
            print(f"Camera {source} ({name}): frames are black.")
            black_backend = black_backend or (name, api)
        else:
            print(f"Camera {source}: using {name} backend.")
            return cap, frame
        cap.release()  # free the device before the next backend tries it

    if black_backend is None:
        sys.exit(f"Could not open camera {source}. Close other apps using it, "
                 "or run with --list-cameras to see which index is your webcam.")
    name, api = black_backend
    cap, frame = try_backend(int(source), api, width, height, fps, seconds=0.2)
    if cap is None or frame is None:
        sys.exit(f"Could not reopen camera {source}.")
    print(f"Camera {source}: using {name} backend, but it only gives BLACK frames.\n"
          "  - Another app may be holding the webcam: close OBS (or remove its webcam source),\n"
          "    Teams, Zoom, the Camera app and browser tabs using the camera.\n"
          "  - Check Windows Settings > Privacy & security > Camera (allow desktop apps).\n"
          "  - If that doesn't help, restart the PC.\n"
          "  - Run with --list-cameras to check the other camera numbers.")
    return cap, frame


def list_cameras(width: int, height: int, fps: int, backend: str = "auto", max_index: int = 5):
    try:  # hide OpenCV's "can't open index N" warnings, the table says it already
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except AttributeError:
        pass
    print("index  backend  result")
    for index in range(max_index + 1):
        for name, api in backend_order(backend):
            cap, frame = try_backend(index, api, width, height, fps, seconds=1.0)
            if cap is None:
                result = "not found"
            elif frame is None:
                result = "opens, but no frames"
            else:
                h, w = frame.shape[:2]
                result = f"{w}x{h}, " + ("BLACK frames" if is_black(frame) else "picture OK")
            if cap is not None:
                cap.release()
            print(f"{index:>5}  {name:<7}  {result}")
    print("Use the index with 'picture OK', e.g. --camera 0 (add --backend msmf/dshow to force one).")


def next_reaction(trigger: ReactionTrigger, hands_reaction: str | None, screen_busy: bool, now: float):
    """The reaction to start this frame, if any.

    Reactions don't stack, so nothing new is looked for while an effect is on screen.
    The trigger also forgets what it had seen: otherwise a gesture shown before an
    effect started (one fired with the 1-8 keys, say) would still count once the
    screen clears, and could fire on the very first frame after it."""
    if screen_busy:
        trigger.reset()
        return None
    return trigger.update(hands_reaction, now)


def window_closed(name: str) -> bool:
    """True once the user has closed the named window with its X button. OpenCV doesn't end
    the program for that: the next imshow() just opened the window again, so the only way
    out was q, Esc or Ctrl+C. Some backends raise for a window that no longer exists."""
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def draw_landmarks(frame, hands):
    h, w = frame.shape[:2]
    for lm in hands:
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 3, (0, 0, 255), -1, cv2.LINE_AA)


def positive(kind):
    """argparse type: a finite number above zero (a zero or negative hold, cooldown or size makes no
    sense). "nan" and "inf" parse as floats but used to get through: --cooldown nan made every
    comparison false, so a held gesture fired again every 0.4 s with no cooldown at all, and
    --hold inf never fired."""
    def parse(text):
        value = kind(text)
        if not math.isfinite(value) or value <= 0:
            raise argparse.ArgumentTypeError(f"must be above 0, got {text}")
        return value
    return parse


def file_frame_period(cap, fallback_fps: float) -> float:
    """Seconds between frames of a video file: its own frame rate, or fallback_fps when the
    container doesn't give a believable one."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (fps and math.isfinite(fps) and 1 <= fps <= 240):
        fps = fallback_fps
    return 1.0 / fps


class FramePacer:
    """Holds a loop to one pass per period. A late pass starts the schedule afresh instead of
    rushing the next frames to catch up."""

    def __init__(self, period: float, clock=time.monotonic, sleep=time.sleep):
        self.period, self.clock, self.sleep = period, clock, sleep
        self.due = clock() + period

    def wait(self) -> None:
        delay = self.due - self.clock()
        if delay > 0:
            self.sleep(delay)
            self.due += self.period
        else:
            self.due = self.clock() + self.period


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="macOS-style gesture reactions for any video call app.")
    ap.add_argument("--camera", default="0", help="webcam index (0, 1, ...) or a video file path")
    ap.add_argument("--width", type=positive(int), default=1280)
    ap.add_argument("--height", type=positive(int), default=720)
    ap.add_argument("--fps", type=positive(int), default=30)
    ap.add_argument("--backend", choices=["auto", "msmf", "dshow"], default="auto",
                    help="camera API; auto tries Media Foundation, then DirectShow, skipping black ones")
    ap.add_argument("--list-cameras", action="store_true",
                    help="show which camera indexes 0-5 work with each backend, then exit")
    ap.add_argument("--no-virtual-cam", action="store_true", help="only show the preview window")
    ap.add_argument("--virtual-device", default=None, metavar="DEVICE",
                    help="virtual camera to send to: on Linux a v4l2loopback path such as /dev/video2, "
                         "on Windows/macOS the device name, e.g. 'OBS Virtual Camera'. "
                         "Default: pyvirtualcam picks the first one it finds")
    ap.add_argument("--no-preview", action="store_true", help="don't open a preview window")
    ap.add_argument("--whatsapp", action="store_true",
                    help="skip the virtual camera and show an unmirrored output window for OBS to capture")
    ap.add_argument("--hold", type=positive(float), default=0.45, help="seconds a gesture must be held")
    ap.add_argument("--cooldown", type=positive(float), default=3.0, help="seconds between reactions")
    args = ap.parse_args(argv)
    if args.whatsapp:
        args.no_virtual_cam = True
    if args.no_virtual_cam and args.no_preview and not args.whatsapp and not args.list_cameras:
        # Nothing would be shown or sent anywhere, and with no window there is no 'q' to quit.
        ap.error("--no-virtual-cam and --no-preview together leave nothing to show; drop one of them")
    return args


def main():
    args = parse_args()
    if args.list_cameras:
        list_cameras(args.width, args.height, args.fps, args.backend)
        return

    require_model()
    cap, frame = open_camera(args.camera, args.width, args.height, args.fps, args.backend)
    is_webcam = args.camera.isdigit()
    h, w = frame.shape[:2]
    print(f"Camera: {w}x{h}")
    if args.whatsapp:
        print(WHATSAPP_STEPS)

    cam = None
    if not args.no_virtual_cam:
        try:
            import pyvirtualcam

            cam = pyvirtualcam.Camera(width=w, height=h, fps=args.fps,
                                      fmt=pyvirtualcam.PixelFormat.BGR, device=args.virtual_device)
            print(f"Virtual camera started: {cam.device}. Pick it as the camera in your call app.")
        except Exception as e:  # noqa: BLE001
            print(f"Virtual camera unavailable ({e}).\n"
                  "Install OBS Studio (it provides 'OBS Virtual Camera'), or run with --no-virtual-cam.")
            if args.no_preview:
                sys.exit(1)

    detect = make_detector()
    trigger = ReactionTrigger(hold_seconds=args.hold, cooldown_seconds=args.cooldown)
    player = EffectPlayer()
    print("Preparing effects...")
    player.preload(w, h)  # build the 3D sprites now, not on the first reaction
    # A webcam delivers frames in real time, and the virtual camera paces sends to --fps. A video
    # file with neither was read as fast as the PC could decode it, so a test clip played several
    # times too fast and a gesture had to be held for several seconds of video to fire.
    pacer = FramePacer(file_frame_period(cap, args.fps)) if not is_webcam and cam is None else None
    detecting, show_landmarks = True, False
    start = last = time.monotonic()
    last_ts = -1
    banner, banner_until = "", 0.0

    try:
        while True:
            frame = read_frame(cap, READ_GRACE_SECONDS if is_webcam else 0.0)
            if frame is None:
                if is_webcam:
                    print(f"The camera stopped sending frames for {READ_GRACE_SECONDS:.0f} seconds; "
                          "stopping. Is another app using it, or was it unplugged?")
                break  # a video file simply ended
            now = time.monotonic()
            dt, last = now - last, now

            hands = []
            if detecting:
                ts = max(int((now - start) * 1000), last_ts + 1)  # must strictly increase
                last_ts = ts
                hands = detect(frame, ts)
                reaction = next_reaction(trigger, classify_frame(hands), player.busy, now)
                if reaction:
                    player.trigger(reaction, w, h)
                    banner, banner_until = reaction.replace("_", " "), now + 1.5
                    print("Reaction:", reaction)

            player.render(frame, dt)

            if cam is not None:
                cam.send(frame)
            if args.whatsapp:
                # Exactly what the other person should see: no mirroring, no text.
                cv2.imshow(OUTPUT_WINDOW, frame)

            if args.no_preview:
                key = cv2.waitKey(1) & 0xFF if args.whatsapp else 255
            else:
                preview = cv2.flip(frame, 1)  # mirror, like a call app's self-view
                if show_landmarks and hands:
                    overlay = frame.copy()
                    draw_landmarks(overlay, hands)
                    preview = cv2.flip(overlay, 1)
                status = "detecting" if detecting else "paused (g)"
                if now < banner_until:
                    status += f" | {banner}"
                cv2.putText(preview, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(PREVIEW_WINDOW, preview)
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            # Closing a window with its X quits too, like q (the output window counts only
            # when it is the sole window, i.e. --whatsapp --no-preview).
            if not args.no_preview and window_closed(PREVIEW_WINDOW):
                break
            if args.no_preview and args.whatsapp and window_closed(OUTPUT_WINDOW):
                break
            if key == ord("g"):
                detecting = not detecting
                # Frames from before the pause would otherwise count towards the
                # hold, so the held gesture would fire on the first frame back.
                trigger.reset()
            elif key == ord("l"):
                show_landmarks = not show_landmarks
            elif key in REACTION_KEYS:
                name = REACTION_KEYS[key]
                # Same feedback as a gesture: the preview's status line names the reaction (it only
                # did for gestures, so a key press for a reaction already playing looked ignored
                # and one that started looked no different).
                if player.trigger(name, w, h):
                    banner, banner_until = name.replace("_", " "), now + 1.5
                    print("Reaction (key):", name)
                else:
                    banner, banner_until = f"{name.replace('_', ' ')} already playing", now + 1.0

            if cam is not None:
                cam.sleep_until_next_frame()
            elif pacer is not None:
                pacer.wait()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        detect.close()
        if cam is not None:
            cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
