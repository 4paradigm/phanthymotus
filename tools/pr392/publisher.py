"""Independent ROS publisher. Generated JPEGs are SOFTWARE TEST INPUT ONLY."""
import io, time
from pathlib import Path
import rclpy
from sensor_msgs.msg import CompressedImage
from PIL import Image, ImageDraw
rclpy.init()
node = rclpy.create_node('pr392_software_input')
pubs = {k: node.create_publisher(CompressedImage, '/pr392/'+k, 10) for k in ('a','b')}
i = 0
while rclpy.ok():
    for key, pub in pubs.items():
        mode = Path('/tmp/pr392/'+key).read_text().strip() if Path('/tmp/pr392/'+key).exists() else 'stop'
        if mode == 'stop': continue
        img = Image.new('RGB', (480,270), (i%255,60,90))
        ImageDraw.Draw(img).text((20,100), f'SOFTWARE TEST INPUT {key} {i}', fill='white')
        buf=io.BytesIO(); img.save(buf,format='JPEG')
        msg=CompressedImage(); msg.format='jpeg'; msg.data=b'bad-jpeg' if mode=='bad' else buf.getvalue()
        pub.publish(msg)
    i+=1; time.sleep(.2)
