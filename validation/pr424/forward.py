import socket,socketserver,select,subprocess
address=subprocess.check_output(["docker","inspect","pr424-core","--format","{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}"],text=True).strip()
class Forward(socketserver.BaseRequestHandler):
 def handle(self):
  with socket.create_connection((address,15678)) as upstream:
   sockets=[self.request,upstream]
   while True:
    ready,_,_=select.select(sockets,[],[],30)
    if not ready:return
    for source in ready:
     data=source.recv(65536)
     if not data:return
     (upstream if source is self.request else self.request).sendall(data)
class Server(socketserver.ThreadingTCPServer):allow_reuse_address=True
with Server(('127.0.0.1',18426),Forward) as server:server.serve_forever()
