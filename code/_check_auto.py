import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

path = 'e:\\信息检索系统\\实践\\最后一次\\cooking\\code\\web_app\\static\\data\\autocomplete_index.json'
with open(path, 'r', encoding='utf-8') as f:
    idx = json.load(f)
print('Prefix count:', len(idx))
total = sum(len(v) for v in idx.values())
print('Total items:', total)
words = set()
for entries in idx.values():
    for e in entries:
        words.add(e['text'])
print('Unique words:', len(words))
for k in list(idx.keys())[:5]:
    print(f'  "{k}": {len(idx[k])} items - {[x["text"] for x in idx[k][:3]]}')
