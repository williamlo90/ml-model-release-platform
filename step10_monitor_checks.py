"""Small, explicitly labeled HTTP controls for monitor response accounting."""

import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread

import step10_monitor as monitor
from step4_preflight import require


def run_controls(plan):
    config=plan['config'];fixture=plan['fixtures']['fraud']
    valid=json.dumps({'scores':fixture['step4_cpu_scores']},separators=(',',':')).encode()
    short=json.dumps({'scores':fixture['step4_cpu_scores'][:1]},separators=(',',':')).encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'

        def log_message(self,*args):
            pass

        def do_GET(self):
            status=503 if self.path=='/unavailable' else 200
            payload={'/valid':valid,'/empty':b'','/malformed':b'{"scores":',
                     '/incomplete':valid,'/short':short,'/unavailable':b'{"code":"LABELED_HTTP_CONTROL"}'}[self.path]
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(payload)+(8 if self.path=='/incomplete' else 0)))
            self.send_header('Connection','close')
            self.end_headers();self.wfile.write(payload);self.close_connection=True

    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    port=server.server_address[1]
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    cases=[('/valid',None),('/empty','RESPONSE_JSON_INVALID'),('/malformed','RESPONSE_JSON_INVALID'),
           ('/incomplete','RESPONSE_INCOMPLETE'),('/short','RESPONSE_CONTRACT_INVALID'),('/unavailable','HTTP_SERVER_ERROR')]
    probes=[]
    try:
        for index,(path,expected) in enumerate(cases):
            response=monitor.request(port,path,config,method='GET')
            failure=monitor.classify(response,fixture)
            require(failure==expected,'HTTP parser control did not match its expected classification.')
            probes.append({'index':index,'path':path,'response':response,'failure':failure,'expected_failure':expected})
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5)
    require(not monitor.port_open(port),'Temporary HTTP control listener remains open.')
    response=monitor.request(port,'/closed',config,method='GET')
    failure=monitor.classify(response,fixture)
    require(failure=='TRANSPORT_ERROR','Closed control port did not produce a transport failure.')
    probes.append({'index':len(probes),'path':'/closed','response':response,'failure':failure,'expected_failure':'TRANSPORT_ERROR'})
    return {'scope':'Labeled temporary loopback parser/accounting controls, not model service traffic or simulated model degradation',
            'temporary_port':port,'port_closed_after':True,'probes':probes,'metrics':monitor.summarize(probes),
            'all_failure_metrics':monitor.summarize(probes[1:])}
