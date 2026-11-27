"""Demo serving revision: forward native inference unchanged, with an explicit fault marker."""

import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler,HTTPServer
import json
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event
from time import sleep


def boot():
    root=Path('/rollback');raw=(root/'manifest.json').read_bytes();manifest=json.loads(raw)
    revision=hashlib.sha256(raw).hexdigest();config=manifest['proxy']
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=manifest['proxy_sha256']:
        raise ValueError('Proxy source hash differs.')
    if hashlib.sha256(Path('/stage/server.py').read_bytes()).hexdigest()!=manifest['native_source_sha256']:
        raise ValueError('Original native server source differs.')
    marker=Path(manifest['fault']['marker'])
    if marker.exists():
        raise ValueError('Demo candidate must start with its fault marker off.')
    stop=Event();server=None
    def stopping(*args):
        stop.set()
    signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
    child=subprocess.Popen([sys.executable,'-u','/stage/server.py'])

    def forward(method,path,payload=None,content_type='application/json'):
        connection=HTTPConnection('127.0.0.1',config['native_port'],timeout=config['native_timeout_seconds'])
        try:
            connection.request(method,path,body=payload,headers={'Content-Type':content_type,'Connection':'close'})
            response=connection.getresponse()
            return response.status,response.read(),response.getheader('Content-Type','application/json')
        finally:
            connection.close()

    def fault_enabled():
        if not marker.exists():
            return False
        value=json.loads(marker.read_bytes())
        if value.get('recipe_sha256')!=revision or value.get('demo') is not True:
            raise ValueError('Candidate-specific fault marker differs.')
        return True

    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'

        def setup(self):
            super().setup();self.connection.settimeout(config['read_timeout_seconds'])

        def log_message(self,*args):
            pass

        def reply(self,status,payload,content_type='application/json'):
            if not isinstance(payload,bytes):
                payload=json.dumps(payload,allow_nan=False,separators=(',',':')).encode()
            self.send_response(status);self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(payload)));self.send_header('Connection','close')
            self.end_headers();self.wfile.write(payload);self.close_connection=True

        def do_GET(self):
            try:
                status,payload,content_type=forward('GET',self.path)
                if self.path=='/health' and status==200:
                    native=json.loads(payload)
                    if native!=manifest['native_identity']:
                        return self.reply(503,{'code':'NATIVE_IDENTITY_MISMATCH'})
                    return self.reply(200,{'serving_revision':revision,'parent_image_id':manifest['parent_image_id'],
                                          'proxy_source_sha256':manifest['proxy_sha256'],'native':native,
                                          'fault_enabled':fault_enabled(),'child_pid':child.pid,'child_running':child.poll() is None})
                self.reply(status,payload,content_type)
            except Exception as error:
                self.reply(503,{'code':'NATIVE_UNAVAILABLE','detail':type(error).__name__})

        def do_POST(self):
            try:
                length=int(self.headers.get('Content-Length','-1'))
                if self.headers.get('Transfer-Encoding') or not 0<length<=config['body_limit_bytes']:
                    return self.reply(400,{'code':'INVALID_FRAMING'})
                payload=self.rfile.read(length)
                if len(payload)!=length:
                    return self.reply(400,{'code':'INVALID_FRAMING'})
            except TimeoutError:
                return self.reply(408,{'code':'REQUEST_TIMEOUT'})
            except ValueError:
                return self.reply(400,{'code':'INVALID_FRAMING'})
            try:
                if self.path=='/predict' and fault_enabled():
                    return self.reply(503,{'code':'CONTROLLED_SERVING_REGRESSION','demo':True,'serving_revision':revision})
                # Normal inference always executes the inherited native server; no scores are stored here.
                status,result,content_type=forward('POST',self.path,payload,self.headers.get('Content-Type','application/json'))
                self.reply(status,result,content_type)
            except Exception as error:
                self.reply(503,{'code':'NATIVE_UNAVAILABLE','detail':type(error).__name__})

    try:
        ready=False
        for _ in range(120):
            if stop.is_set() or child.poll() is not None:
                break
            try:
                status,payload,_=forward('GET','/health')
                ready=status==200 and json.loads(payload)==manifest['native_identity']
            except Exception:
                ready=False
            if ready:
                break
            sleep(.1)
        if not ready:
            raise RuntimeError('Original native server did not become ready.')
        server=HTTPServer(('0.0.0.0',config['port']),Handler);server.timeout=.2
        print(json.dumps({'event':'proxy_ready','serving_revision':revision,'child_pid':child.pid,'fault_enabled':False}),flush=True)
        while not stop.is_set() and child.poll() is None:
            server.handle_request()
    finally:
        if server:
            server.server_close()
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill();child.wait(timeout=3)
        print(json.dumps({'event':'native_child_stopped','child_pid':child.pid,'returncode':child.returncode}),flush=True)


if __name__=='__main__':
    boot()
