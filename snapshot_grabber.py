import os
import re
import time
from urllib.parse import urljoin

import cv2
import requests
import asyncio

try:
    import aiohttp
except Exception:
    aiohttp = None


def ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def save_bytes(content: bytes, out_path: str) -> None:
    with open(out_path, "wb") as f:
        f.write(content)
    print(f"Saved: {out_path}")


def _grab_one_mjpeg_frame(url: str, out_dir: str, basename: str, boundary: str, verify_ssl: bool) -> str | None:
    """Grab a single JPEG frame from an MJPEG multipart stream."""
    # Ensure boundary starts with -- per RFC
    if not boundary.startswith('--'):
        boundary = '--' + boundary

    try:
        with requests.get(url, stream=True, timeout=15, verify=verify_ssl) as resp:
            resp.raise_for_status()

            buffer = b""
            for chunk in resp.iter_content(chunk_size=4096):
                if not chunk:
                    continue
                buffer += chunk
                # Prefer robust SOI/EOI scan regardless of boundary alignment
                while True:
                    soi = buffer.find(b"\xff\xd8")
                    if soi == -1:
                        break
                    eoi = buffer.find(b"\xff\xd9", soi + 2)
                    if eoi == -1:
                        # keep buffer, wait for more data
                        break
                    jpeg = buffer[soi:eoi + 2]
                    # Trim buffer up to end of this jpeg to continue scanning
                    buffer = buffer[eoi + 2:]
                    if len(jpeg) > 1024:  # ignore tiny junk
                        out_path = os.path.join(out_dir, f"{basename}_mjpeg_{int(time.time())}.jpg")
                        with open(out_path, 'wb') as f:
                            f.write(jpeg)
                        print(f"Saved: {out_path}")
                        return out_path
            return None
    except Exception as e:
        print(f"MJPEG grab error: {e}")
        return None


def grab_once(url: str, out_dir: str = "snapshots", basename: str = "snapshot", verify_ssl: bool = True) -> str | None:
    ensure_dir(out_dir)

    try:
        r = requests.get(url, timeout=10, allow_redirects=True, verify=verify_ssl)
        r.raise_for_status()
    except Exception as e:
        print(f"❌ GET failed: {e}")
        return None

    ct = (r.headers.get("Content-Type") or "").lower()
    print(f"Content-Type: {ct}")

    # Case 0: MJPEG multipart stream
    if ct.startswith('multipart/x-mixed-replace'):
        # Extract boundary
        m = re.search(r'boundary=([^;\s]+)', ct)
        boundary = m.group(1) if m else 'frame'
        # Use streaming request to parse parts
        return _grab_one_mjpeg_frame(r.url, out_dir, basename, boundary, verify_ssl)

    # Case 1: direct image
    if ct.startswith("image/"):
        ext = ct.split("/")[-1].split(";")[0] or "jpg"
        out_path = os.path.join(out_dir, f"{basename}_{int(time.time())}.{ext}")
        save_bytes(r.content, out_path)
        return out_path

    # Case 2: HTML -> parse <img> or m3u8
    html = r.text
    img_urls = re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', html, flags=re.I)
    img_urls = [urljoin(r.url, u) for u in img_urls]
    print(f"Found {len(img_urls)} <img> URLs")

    for idx, iu in enumerate(img_urls, start=1):
        try:
            ir = requests.get(iu, timeout=10, verify=verify_ssl)
            if ir.ok and (ir.headers.get("Content-Type") or "").lower().startswith("image/"):
                ext = ir.headers.get("Content-Type", "image/jpeg").split("/")[-1].split(";")[0]
                out_path = os.path.join(out_dir, f"{basename}_img_{idx}_{int(time.time())}.{ext}")
                save_bytes(ir.content, out_path)
                return out_path
        except Exception as e:
            print("img fetch error:", e)

    # Try HLS m3u8 in HTML
    m3u8s = re.findall(r'https?://[^"\']+\.m3u8[^"\']*', html)
    print(f"Found {len(m3u8s)} m3u8 URLs")
    for mu in m3u8s:
        print("Attempting OpenCV capture:", mu)
        cap = cv2.VideoCapture(mu)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                out_path = os.path.join(out_dir, f"{basename}_frame_{int(time.time())}.jpg")
                cv2.imwrite(out_path, frame)
                cap.release()
                print(f"Saved: {out_path}")
                return out_path
            cap.release()

    print("❌ No image/frame obtained")
    return None


async def async_mjpeg_grab(url: str, out_dir: str = "snapshots", basename: str = "snapshot_async",
                            verify_ssl: bool = True, max_images: int = 10, target_fps: float = 5.0) -> int:
    """Asynchronously stream an MJPEG and save frames at approximately target_fps.

    This function is resilient: it auto-reconnects if the server closes the connection
    until max_images are saved.
    """
    if aiohttp is None:
        print("aiohttp not installed. Please install with: pip install aiohttp")
        return 0

    ensure_dir(out_dir)

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=15, sock_read=None)
    connector = None
    if not verify_ssl:
        connector = aiohttp.TCPConnector(ssl=False)

    saved = 0
    min_interval = 1.0 / max(target_fps, 0.1)
    last_saved_ts = 0.0

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        while saved < max_images:
            try:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        print(f"HTTP {resp.status}")
                        await asyncio.sleep(2)
                        continue
                    ct = (resp.headers.get('Content-Type') or '').lower()
                    print(f"Async Content-Type: {ct}")

                    buffer = bytearray()
                    async for chunk in resp.content.iter_chunked(32768):
                        if not chunk:
                            continue
                        buffer.extend(chunk)
                        # Extract JPEGs by SOI/EOI markers rapidly
                        while True:
                            soi = buffer.find(b"\xff\xd8")
                            if soi == -1:
                                break
                            eoi = buffer.find(b"\xff\xd9", soi + 2)
                            if eoi == -1:
                                break
                            jpeg = bytes(buffer[soi:eoi + 2])
                            del buffer[:eoi + 2]
                            now = time.time()
                            if now - last_saved_ts >= min_interval and len(jpeg) > 1024:
                                # Use timestamp+counter to avoid overwrite
                                ts = time.strftime('%Y%m%d_%H%M%S')
                                out_path = os.path.join(out_dir, f"{basename}_{ts}_{saved+1}.jpg")
                                with open(out_path, 'wb') as f:
                                    f.write(jpeg)
                                print(f"Saved: {out_path}")
                                saved += 1
                                last_saved_ts = now
                                if saved >= max_images:
                                    return saved
                    # If stream ends naturally, loop will reconnect
            except Exception as e:
                print(f"Async stream error: {e}")
                await asyncio.sleep(2)

    return saved


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Grab a snapshot image from a URL")
    parser.add_argument("url", help="Page or image URL")
    parser.add_argument("--out", default="snapshots", help="Output directory")
    parser.add_argument("--n", type=int, default=3, help="Number of snapshots to save")
    parser.add_argument("--insecure", action="store_true", help="Disable SSL verification for HTTPS requests")
    parser.add_argument("--async-mjpeg", action="store_true", help="Use async MJPEG streaming mode")
    parser.add_argument("--fps", type=float, default=5.0, help="Target FPS for async MJPEG saving")
    args = parser.parse_args()

    ensure_dir(args.out)

    if args.async_mjpeg:
        total = asyncio.run(async_mjpeg_grab(
            args.url,
            out_dir=args.out,
            basename="snapshot",
            verify_ssl=not args.insecure,
            max_images=args.n,
            target_fps=args.fps,
        ))
        print(f"\nTotal saved: {total}")
    else:
        saved = 0
        for i in range(args.n):
            print(f"\n[Grab {i+1}/{args.n}] {args.url}")
            path = grab_once(args.url, args.out, basename="snapshot", verify_ssl=not args.insecure)
            if path:
                saved += 1
            time.sleep(1.0)

        print(f"\nTotal saved: {saved}")


