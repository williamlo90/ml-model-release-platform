"""Verify portfolio documentation and screenshot provenance without model execution."""
from pathlib import Path
import hashlib,json,re,sys
from urllib.parse import urlsplit,unquote

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(root):
    root=Path(root).resolve()
    manifest=json.loads((root/'docs/screenshots/manifest.json').read_text(encoding='utf-8'))
    plan=json.loads((root/'docs/screenshots.json').read_text(encoding='utf-8'))
    assert manifest['model_executions']==0
    assert len(manifest['screenshots'])==len(plan['screenshots'])
    for entry in manifest['screenshots']:
        image=root/'docs/screenshots'/entry['file']
        assert sha(image)==entry['sha256'],f'Screenshot changed: {image.name}'
        assert image.read_bytes().startswith((b'\x89PNG\r\n\x1a\n',b'\xff\xd8\xff'))
        source=root/entry['source']
        if source.exists():assert sha(source)==entry['source_sha256'],f'Screenshot source changed: {entry["source"]}'
        if entry.get('cells'):
            nb=json.loads(source.read_text(encoding='utf-8'))
            assert all(nb['cells'][i].get('outputs') for i in entry['cells'])
            report=root/'docs/screenshots'/entry['report']
            assert sha(report)==entry['report_sha256']
            assert '<main>' in report.read_text(encoding='utf-8')
    links=0
    for relative in ['README.md','docs/SCREENSHOTS.md']:
        text=(root/relative).read_text(encoding='utf-8')
        assert '{{' not in text and 'TODO' not in text
        for match in re.finditer(r'!?\[[^\]]*\]\((<[^>]+>|[^\s)]+)\)',text):
            target=match.group(1).strip('<>');url=urlsplit(target)
            if url.scheme or target.startswith('#'):continue
            resolved=(root/relative).parent/unquote(url.path)
            assert resolved.resolve().is_relative_to(root),'Link escapes project'
            assert resolved.exists(),f'Broken local link: {relative}: {target}'
            links+=1
    readme=(root/'README.md').read_text(encoding='utf-8')
    assert len(re.findall(r'^# ',readme,re.M))==1
    assert all(h in readme for h in ['## Problem','## Approach','## Results'])
    assert len(readme.split())<=300,'Keep the recruiter README below 300 words'
    assert len(re.findall(r'^\d\. ',readme,re.M))==4
    return {'project':root.name,'readme_words':len(readme.split()),'screenshots':len(manifest['screenshots']),'verified_local_links':links,'screenshot_hashes':'verified','model_executions':0}

if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]
    print(json.dumps(verify(root),indent=2))
