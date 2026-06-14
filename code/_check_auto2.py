import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

with open('e:\\信息检索系统\\实践\\最后一次\\cooking\\code\\web_app\\static\\data\\autocomplete_index.json', 'r', encoding='utf-8') as f:
    idx = json.load(f)

print(f'Prefix entries: {len(idx)}')
total = sum(len(v) for v in idx.values())
print(f'Total items: {total}')

for q in ['兵马', '大雁', '钟楼', '西安', '华清', '回民', '怎么', '门票']:
    s = idx.get(q, [])
    if s:
        print(f'\n"{q}":')
        for x in s[:5]:
            clean_text = x['text'].replace('\n', ' ')[:40]
            print(f'  [{x["type"]:>11}] {clean_text}')
    else:
        print(f'\n"{q}": (empty)')
