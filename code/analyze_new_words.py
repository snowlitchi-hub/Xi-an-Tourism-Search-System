# -*- coding: utf-8 -*-
"""分析 new_words.json 中200个候选词的分布"""
import json

with open(r'E:\信息检索系统\实践\最后一次\cooking\code\output\new_words.json', encoding='utf-8') as f:
    nw = json.load(f)

print(f'总候选词: {len(nw)}')
print(f'PMI>=30: {sum(1 for w in nw if w["pmi"]>=30)}')
print(f'PMI>=20: {sum(1 for w in nw if w["pmi"]>=20)}')
print(f'PMI>=10: {sum(1 for w in nw if w["pmi"]>=10)}')

# min entropy distribution
print(f'\nmin_entropy>=2.0: {sum(1 for w in nw if min(w["left_entropy"],w["right_entropy"])>=2.0)}')
print(f'min_entropy>=1.5: {sum(1 for w in nw if min(w["left_entropy"],w["right_entropy"])>=1.5)}')
print(f'min_entropy>=1.0: {sum(1 for w in nw if min(w["left_entropy"],w["right_entropy"])>=1.0)}')

# Both conditions
print(f'\n(PMI>=30 OR min_entropy>=1.5): {sum(1 for w in nw if w["pmi"]>=30 or min(w["left_entropy"],w["right_entropy"])>=1.5)}')
print(f'(PMI>=30 OR min_entropy>=2.0): {sum(1 for w in nw if w["pmi"]>=30 or min(w["left_entropy"],w["right_entropy"])>=2.0)}')
print(f'(PMI>=25 OR min_entropy>=1.5): {sum(1 for w in nw if w["pmi"]>=25 or min(w["left_entropy"],w["right_entropy"])>=1.5)}')

# Print all 200 words for manual inspection
print('\n全部200个候选词（PMI降序）:')
for i, w in enumerate(nw):
    tag = ''
    if min(w['left_entropy'], w['right_entropy']) >= 1.5:
        tag = ' [GOOD]'
    elif w['pmi'] >= 30:
        tag = ' [HIGH_PMI]'
    print(f'  {i+1}. {w["word"]}: PMI={w["pmi"]:.1f}, L={w["left_entropy"]:.2f}, R={w["right_entropy"]:.2f}{tag}')
