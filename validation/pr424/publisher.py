"""Synthetic software-only ROS inputs. No robot/device connections."""
import io,json,time,zlib,struct,ssl,urllib.request
import rclpy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from pathlib import Path
ctx=ssl._create_unverified_context()
formats={'png':'image/png','jpeg':'image/jpeg','depth':'image/depth-zlib','fields':'data/json'}
for name,fmt in formats.items():
 req=urllib.request.Request('https://127.0.0.1:15678/api/topics/register',data=json.dumps({'topic':'/pr424/'+name,'format':fmt,'mcp_id':'software-test'}).encode(),headers={'Content-Type':'application/json'})
 for attempt in range(60):
  try: urllib.request.urlopen(req,context=ctx);break
  except Exception: time.sleep(1)
rclpy.init();node=rclpy.create_node('pr424_software_inputs')
pubs={n:node.create_publisher(String if n=='fields' else CompressedImage,'/pr424/'+n,10) for n in formats}

encoded={}
for name in ['png','jpeg']:
 encoded[name]=Path('/source/validation/pr424/input.'+name).read_bytes()
# depth frame header matches the existing renderer protocol
encoded['depth']=zlib.compress(struct.pack('<307200H',*([1000]*307200)))
try:
 i=0
 while True:
  for name in ['png','jpeg','depth']:
   m=CompressedImage();m.format=formats[name];m.data=encoded[name];pubs[name].publish(m)
  phase=(i//12)%4
  payload=[{'measurement':{'min':2,'max':5},'status':'ready'},{'measurement':{'min':3}},{'measurement':None},{'measurement':{'max':7}}][phase]
  m=String();m.data=json.dumps(payload);pubs['fields'].publish(m)
  i+=1;time.sleep(.25)
finally:
 node.destroy_node();rclpy.shutdown()
