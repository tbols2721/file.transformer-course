import socket, threading
with socket.socket() as server:
    server.bind(("127.0.0.1", 0)); server.listen(1); server.settimeout(5)
    def send():
        with socket.create_connection(server.getsockname(), timeout=5) as client:
            client.sendall(b"hello\n")
    thread = threading.Thread(target=send); thread.start()
    connection, _ = server.accept()
    with connection, connection.makefile("rb") as stream: connection.settimeout(5); print(stream.readline().decode().strip())
    thread.join(timeout=5)
