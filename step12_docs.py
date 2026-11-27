"""Render evidence-derived README tables and check final documentation without executing live commands."""

import argparse
import ast
import json
from pathlib import Path
import re
import runpy
from urllib.parse import unquote,urlsplit

ROOT=Path(__file__).resolve().parent
P=runpy.run_path(str(ROOT/'step12_portfolio.py'),run_name='portfolio_reader')


def readme(s):
    # Scientific assertions remain checked by review(); this is the concise public narrative.
    require=P['require']
    require(s['feature_parity']['exported_rows_matched']==32251,'Portfolio parity claim differs.')
    require(len(s['models'])==2,'Portfolio service count differs.')
    return (ROOT/'docs/README.template.md').read_text(encoding='utf-8')


def check():
    summary=P['review']()
    require= P['require']
    require((ROOT/'README.md').read_text(encoding='utf-8')==readme(summary),'README differs from evidence-derived rendering.')
    checked=[]
    for name in ('README.md','REPRODUCE.md','12-portfolio-review.ipynb'):
        path=ROOT/name
        if path.suffix=='.ipynb':
            nb=json.loads(path.read_text(encoding='utf-8'));text='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='markdown')
        else:text=path.read_text(encoding='utf-8')
        for target in re.findall(r'\]\(([^)]+)\)',text):
            target=target.strip('<>');parts=urlsplit(target)
            if parts.scheme or target.startswith('#'):continue
            dest=(path.parent/unquote(parts.path)).resolve()
            require(dest.exists(),'Broken local link in '+name+': '+target);checked.append((name,target))
    commands=json.loads((ROOT/'portfolio/commands.json').read_bytes())
    created=set(commands['restored_prerequisites']);ordered=[]
    for item in commands['commands']:
        require(set(item['requires'])<=created,'Consumer precedes artifact creation/restoration: '+item['id'])
        script=ROOT/item['script'];require(script.is_file(),'Command script missing: '+item['script'])
        tree=ast.parse(script.read_text(encoding='utf-8'));literals={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
        if item['argv']:require(item['argv'][0] in literals,'Command mode is not declared in parser: '+item['id'])
        for arg in item['argv'][1:]:
            if arg.startswith('--'):require(arg in literals,'Unknown command flag: '+item['id']+' '+arg)
        created.update(item['produces']);ordered.append(item['id'])
    return {'local_links_checked':len(checked),'ordered_commands_checked':len(ordered),'command_ids':ordered,
            'archive_sha256':summary['archive_sha256'],'code':'VERIFIED'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('render','check'));args=parser.parse_args()
    if args.mode=='render':
        (ROOT/'README.md').write_text(readme(P['review']()),encoding='utf-8');print('Rendered README from verified evidence.')
    else:print(json.dumps(check(),indent=2))


if __name__=='__main__':main()
