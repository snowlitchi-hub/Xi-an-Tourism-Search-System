# -*- coding: utf-8 -*-
"""测试重排序效果"""
import sys
import json
sys.path.insert(0, r'E:\信息检索系统\实践\最后一次\cooking\code\web_app')
import config
sys.path.insert(0, r'E:\信息检索系统\实践\最后一次\cooking\code')
from search_module import SearchModule

sm = SearchModule(config)
print('=' * 60)
print('重排序测试')
print('=' * 60)

# Test 1: 兵马俑
r = sm.search('兵马俑')
t = r['results'][0]
print('\n[Test 1] 查询: 兵马俑')
print(f'  total={r["total"]}')
print(f'  Top1: doc_id={t["doc_id"]} source={t["source"]}')
print(f'        title={t["title"][:40]}')
print(f'        bm25={t["bm25_score"]} final={t["final_score"]}')
# 检查Top3是否都是attraction
top3 = [(x['doc_id'], x['source'], x['final_score']) for x in r['results'][:3]]
print(f'  Top3: {top3}')
if t['source'] == 'attraction':
    print('  PASS: 官方文档排在第一位')
else:
    print('  FAIL: 官方文档未排第一')

# Test 2: 朱雀门
r2 = sm.search('朱雀门')
print('\n[Test 2] 查询: 朱雀门')
print(f'  total={r2["total"]}')
if r2['results']:
    t2 = r2['results'][0]
    print(f'  Top1: doc_id={t2["doc_id"]} source={t2["source"]}')
    print(f'        title={t2["title"][:40]}')
    print(f'        bm25={t2["bm25_score"]} final={t2["final_score"]}')
    if t2['source'] == 'attraction':
        print('  PASS: 官方文档排在第一位')
    else:
        print('  FAIL: 官方文档未排第一')
else:
    print('  (无结果)')

# Test 3: 兵马俑怎么去（多词查询）
r3 = sm.search('兵马俑怎么去')
print('\n[Test 3] 查询: 兵马俑怎么去')
print(f'  total={r3["total"]}')
t3 = r3['results'][0]
print(f'  Top1: doc_id={t3["doc_id"]} source={t3["source"]}')
print(f'        title={t3["title"][:40]}')
print(f'        bm25={t3["bm25_score"]} final={t3["final_score"]}')
# 检查Top3是否有attraction
top3_3 = [(x['doc_id'], x['source'], x['final_score']) for x in r3['results'][:5]]
print(f'  Top5: {top3_3}')
if any(x[1] == 'attraction' for x in top3_3):
    print('  PASS: 官方文档在Top5内')
else:
    print('  FAIL: 官方文档不在Top5内')

print('\n' + '=' * 60)
print('测试完成')
print('=' * 60)
