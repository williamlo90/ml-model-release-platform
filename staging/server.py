"""Local staging HTTP transport and cached native CPU adapters; no training."""

import hashlib
import json
import math
from pathlib import Path
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version

sys.path.insert(0, '/app')
import container_check
from jsonschema import Draft202012Validator

ROOT=Path('/stage')


def require(value, message):
    if not value:
        raise ValueError(message)


class Adapter:
    def __init__(self, candidate, limits):
        self.candidate,self.limits=candidate,limits
        self.cfg=container_check.read('model/adapter_config.json')
        schemas=container_check.read('model/schemas.json')
        self.input=Draft202012Validator(schemas['input'])
        self.output=Draft202012Validator(schemas['output'])
        model_path=Path('/app/model')
        if candidate['role']=='reranker':
            import torch
            from transformers import BertForSequenceClassification, BertTokenizerFast
            torch.set_num_threads(self.cfg['threads'])
            torch.set_num_interop_threads(1)
            torch.backends.mkldnn.enabled=False
            self.torch=torch
            self.tokenizer=BertTokenizerFast.from_pretrained(model_path/'checkpoint',local_files_only=True)
            self.model,info=BertForSequenceClassification.from_pretrained(
                model_path/'checkpoint',local_files_only=True,use_safetensors=True,output_loading_info=True)
            require(not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),
                    'Checkpoint keys differ.')
            require([self.model.config.id2label[i] for i in range(4)]==self.cfg['labels'],'Labels differ.')
            self.model=self.model.to(device='cpu',dtype=torch.float32).eval()
            self.gains=torch.tensor(self.cfg['gains'],dtype=torch.float32)
        else:
            from lightgbm import Booster
            self.model=Booster(model_str=(model_path/'lightgbm.txt').read_text(encoding='utf-8'))
            require(self.model.feature_name()==self.cfg['feature_columns']
                    and self.model.num_trees()==self.cfg['rounds'],'Feature order or tree count differs.')

    def predict(self, request):
        errors=list(self.input.iter_errors(request))
        require(not errors,'Request differs from the registered schema.')
        if self.candidate['role']=='reranker':
            query,titles=request['query'],request['titles']
            require(query.strip() and len(query)<=self.limits['max_query_chars']
                    and len(titles)<=self.limits['max_titles']
                    and all(t.strip() and len(t)<=self.limits['max_title_chars'] for t in titles),
                    'Query/title text or batch limit differs.')
            encoded=self.tokenizer([query]*len(titles),titles,truncation=True,padding='max_length',
                                   max_length=self.cfg['max_length'],return_tensors='pt')
            with self.torch.inference_mode():
                scores=(self.model(**encoded).logits.float().softmax(dim=-1) @ self.gains).tolist()
            count=len(titles)
        else:
            import numpy as np
            rows=request['features']
            require(len(rows)<=self.limits['max_feature_rows']
                    and all(type(v) is int and 0<=v<=2**63-1 for row in rows for v in row.values()),
                    'Features require nonnegative int64 values within the batch limit.')
            matrix=np.asarray([[row[k] for k in self.cfg['feature_columns']] for row in rows],dtype=np.int64)
            scores=self.model.predict(matrix,num_iteration=self.cfg['rounds'],num_threads=self.cfg['threads']).tolist()
            count=len(rows)
        result={'scores':scores}
        if len(scores)!=count or any(not math.isfinite(s) for s in scores) or list(self.output.iter_errors(result)):
            raise RuntimeError('OUTPUT_CONTRACT_INVALID')
        return result


def unique_object(pairs):
    result={}
    for key,value in pairs:
        require(key not in result,'Duplicate JSON key.')
        result[key]=value
    return result


def boot():
    raw=(ROOT/'manifest.json').read_bytes()
    manifest=json.loads(raw)
    for name,expected in manifest['files_sha256'].items():
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,'Serving source checksum differs.')
    candidate,module=container_check.verify_image_inputs()
    for key in ('candidate_sha256','package_sha256','model_name','model_version','run_id','role'):
        require(candidate[key]==manifest['parent_identity'][key],f'Parent {key} differs.')
    adapter=Adapter(candidate,manifest['limits'])
    identity={'staging_sha256':hashlib.sha256(raw).hexdigest(),**manifest['parent_identity'],
              'server_sha256':manifest['files_sha256']['server.py'],'status':'ready',
              'adapter':'cached native CPU; query/titles' if candidate['role']=='reranker' else 'cached native CPU; named precomputed features',
              'threads':adapter.cfg['threads'],'workers':1,'bert_mkldnn_enabled':False if candidate['role']=='reranker' else None,
              'limits':manifest['limits'],
              'runtime_packages':{name:version(name) for name in candidate['runtime_packages']}}

    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'

        def setup(self):
            super().setup()
            self.connection.settimeout(manifest['limits']['request_read_timeout_seconds'])

        def log_message(self,*args):
            pass

        def reply(self,status,data):
            payload=json.dumps(data,allow_nan=False,separators=(',',':')).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(payload)))
            self.send_header('Connection','close')
            self.end_headers()
            self.wfile.write(payload)
            self.close_connection=True

        def do_GET(self):
            self.reply(200,identity) if self.path=='/health' else self.reply(404,{'code':'NOT_FOUND'})

        def do_POST(self):
            if self.path!='/predict':
                return self.reply(404,{'code':'NOT_FOUND'})
            if self.headers.get_content_type()!='application/json':
                return self.reply(415,{'code':'CONTENT_TYPE_INVALID'})
            try:
                require(not self.headers.get('Transfer-Encoding'),'Chunked input is unsupported.')
                length=int(self.headers.get('Content-Length','-1'))
                require(0<length<=manifest['limits']['max_body_bytes'],'Invalid request length.')
                payload=self.rfile.read(length)
                require(len(payload)==length,'Request body is truncated.')
                request=json.loads(payload,object_pairs_hook=unique_object,
                                   parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            except TimeoutError:
                return self.reply(408,{'code':'REQUEST_TIMEOUT'})
            except (ValueError,UnicodeError):
                return self.reply(400,{'code':'INVALID_JSON'})
            try:
                result=adapter.predict(request)
            except ValueError:
                return self.reply(422,{'code':'INPUT_CONTRACT_INVALID'})
            except Exception:
                return self.reply(500,{'code':'INFERENCE_FAILED'})
            self.reply(200,result)

    server=HTTPServer(('0.0.0.0',8080),Handler)
    server.timeout=30
    print(json.dumps({'event':'ready',**identity}),flush=True)
    server.serve_forever()


if __name__=='__main__':
    boot()
