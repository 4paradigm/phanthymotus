def load_detector(on_status=None):
    from utils.model_downloader import ensure_garment_model
    from utils.model_progress import fetch_status
    from plugins.ort_worker import get_worker
    from plugins.garment_detection import GarmentDetector
    progress, _ = fetch_status(on_status, 'garment')
    path = ensure_garment_model(progress_cb=progress)
    if on_status:
        on_status('Loading garment ONNX session')
    session = get_worker().load('garment', path, ['CPUExecutionProvider'],
                                options={'intra_op_num_threads': 2})
    return GarmentDetector(session)


def stamp_ns(msg):
    t = msg.header.stamp
    return t.sec * 10**9 + t.nanosec
