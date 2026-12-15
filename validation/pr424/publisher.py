"""Synthetic software-only ROS inputs. No robot/device connections."""
import json
import os
from pathlib import Path
import ssl
import struct
import time
import urllib.error
import urllib.request
import zlib

REGISTER_URL = 'https://127.0.0.1:15678/api/topics/register'
FORMATS = {'png': 'image/png', 'jpeg': 'image/jpeg', 'depth': 'image/depth-zlib', 'fields': 'data/json'}
ATTEMPTS = 60


def load_ssl_context(cert_path):
    for attempt in range(ATTEMPTS):
        try:
            return ssl.create_default_context(cafile=cert_path)
        except FileNotFoundError:
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(1)


def register_topics(formats, context, url=REGISTER_URL):
    for name, fmt in formats.items():
        topic = '/pr424/' + name
        req = urllib.request.Request(
            url,
            data=json.dumps({'topic': topic, 'format': fmt, 'mcp_id': 'software-test'}).encode(),
            headers={'Content-Type': 'application/json'},
        )
        for attempt in range(ATTEMPTS):
            try:
                with urllib.request.urlopen(req, context=context, timeout=5) as response:
                    if not 200 <= response.status < 300:
                        raise RuntimeError(f'{topic}: HTTP {response.status}')
                break
            except OSError as exc:
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                transient = isinstance(reason, (ConnectionRefusedError, ConnectionResetError, TimeoutError))
                if isinstance(exc, urllib.error.HTTPError) or not transient or attempt == ATTEMPTS - 1:
                    raise RuntimeError(f'{topic} registration failed on attempt {attempt + 1}: {exc}') from exc
                time.sleep(1)


def main():
    cert_path = os.environ.get('PR424_CA_CERT', '/work/resource/certs/cert.pem')
    try:
        context = load_ssl_context(cert_path)
        register_topics(FORMATS, context)
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f'PR424 publisher startup failed (CA: {cert_path}): {exc}') from exc

    import rclpy
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node('pr424_software_inputs')
    pubs = {
        name: node.create_publisher(String if name == 'fields' else CompressedImage, '/pr424/' + name, 10)
        for name in FORMATS
    }
    encoded = {}
    for name in ['png', 'jpeg']:
        encoded[name] = Path('/source/validation/pr424/input.' + name).read_bytes()
    # Depth frame header matches the existing renderer protocol.
    encoded['depth'] = zlib.compress(struct.pack('<307200H', *([1000] * 307200)))
    try:
        i = 0
        while True:
            for name in ['png', 'jpeg', 'depth']:
                m = CompressedImage()
                m.format = FORMATS[name]
                m.data = encoded[name]
                pubs[name].publish(m)
            phase = (i // 12) % 4
            payload = [
                {'measurement': {'min': 2, 'max': 5}, 'status': 'ready'},
                {'measurement': {'min': 3}},
                {'measurement': None},
                {'measurement': {'max': 7}},
            ][phase]
            m = String()
            m.data = json.dumps(payload)
            pubs['fields'].publish(m)
            i += 1
            time.sleep(.25)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
