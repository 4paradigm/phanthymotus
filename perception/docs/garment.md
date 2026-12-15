# Manual garment review

Enable `plugins.garment.enabled` and set `plugins.garment.weights` to the read-only path of the DeepFashion2 YOLOv8s segmentation checkpoint. Install `plugins/requirements.garment.txt` in the opt-in Perception environment. The detector checks the SHA-256 pinned in `plugins/garment_model.py` before loading. Neither card is registered by default.

Connect a fixed overhead JPEG to `garment_detection`. Optional depth requires `image/depth-zlib`, factory calibration in the depth port's `camera_info.vendor.realsense_rgbd` (`color` plus `depth_to_color`, rotation column-major and translation in metres), and the same nonempty USB descriptor serial in `camera_info.vendor.serial` on both the RGB and depth ports. Never compare against the depth port's `vendor.sdk_serial`. Start the sensors first. If identity or calibration is missing, connect JPEG alone. Depth is paired within 250 ms. Inspect `depth_status` for availability.

Route `<JPEG topic>/garment` (`std_msgs/String`, `data/json`) to `garment_folding`. The `garment/1` payload includes source topic, capture `stamp_ns` (Unix time), image size, objects, status, outline and landmark pixels when available, and optional camera-space millimetres. Clocks must be synchronized. Only frames up to three seconds old qualify for preview.

Place one shirt collar-up. `preview_right` inspects without advancing. `preview` starts a sequence; after each manual fold, use `check_next` on a newer frame. `info` reports progress and `reset` clears it. Outputs are for visual review only. Optional `plugins.garment.tables` maps each result topic to `path` and `frame` for table-plane projections. Use a calibration made for the same camera, resolution and pose. No motion or actuation is provided.
