"""Deterministic local eval authoring. Never imports a model or touches CUDA."""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / 'code/evals/tasks'

# Hand-authored from the named explainers; source quotes are attached automatically.
QA = [
('attention_is_all_you_need_1706.03762', [
('What nonlinearity is used in the original position-wise FFN?', ['ReLU']),
('How many encoder layers does the base Transformer have?', ['six','6']),
('What is the base model hidden width?', ['512']),
('What normalization follows residual addition in the original Transformer?', ['layer normalization','LayerNorm'])]),
('hu_lora_2106.09685', [
('What does LoRA stand for?', ['Low-Rank Adaptation']),
('Which adapter factor is initialized to zero in the explainer?', ['B']),
('Is the original pretrained weight trained or frozen?', ['frozen']),
('What symbol denotes the adapter rank?', ['r'])]),
('devlin_bert_1810.04805', [
('What percentage of tokens is selected for prediction?', ['15%','15 percent']),
('What does NSP stand for?', ['next sentence prediction']),
('Which special token supplies the classification summary?', ['[CLS]']),
('Which token separates segments?', ['[SEP]'])]),
('lewis_rag_2005.11401', [
('Which pretrained generator does the original RAG use?', ['BART']),
('Which encyclopedia supplies the indexed passages?', ['Wikipedia']),
('What kind of memory resides in model parameters?', ['parametric memory','parametric']),
('What similarity operation compares query and passage vectors?', ['dot product','dot products'])]),
('wei_chain_of_thought_2201.11903', [
('Is chain-of-thought prompting a training-time or inference-time intervention?', ['inference-time','inference time']),
('How many tennis balls does Roger end with in the example?', ['11','eleven']),
('How many apples remain in the second example?', ['9','nine']),
('What term means prompting with a small number of solved examples?', ['few-shot','few shot'])]),
('yao_react_2210.03629', [
('Which three elements alternate in ReAct?', ['thoughts actions observations','thoughts, actions, and observations']),
('Who actually executes the model-selected action?', ['host program','a host program']),
('Which encyclopedia is searched in the QA actions?', ['Wikipedia']),
('What is the returned result of an external action called?', ['observation','an observation'])]),
('fedus_switch_transformers_2101.03961', [
('How many experts does Switch select per token?', ['one','1']),
('Which pretrained architecture does the explainer start with?', ['T5']),
('What neural subnetwork is an expert?', ['FFN','feed-forward network']),
('What adjustable allowance handles uneven token routing?', ['capacity factor','a capacity factor'])]),
('ainslie_gqa_2305.13245', [
('What does GQA stand for?', ['grouped-query attention','grouped query attention']),
('What is continued pretraining after conversion called?', ['uptraining']),
('Which arithmetic operation pools key projection matrices?', ['averaging','average','mean']),
('What attention variant is GQA with one group?', ['MQA','multi-query attention'])]),
('dao_flashattention_2205.14135', [
('What does IO stand for in the explainer?', ['input/output','input output']),
('What abbreviation denotes the small fast on-chip storage?', ['SRAM']),
('Does dense FlashAttention change the attention definition or its evaluation order?', ['evaluation order','its evaluation order']),
('What is recreated during backward instead of stored?', ['probabilities','attention probabilities'])]),
('dettmers_qlora_2305.14314', [
('How many bits store the frozen base?', ['4','four','4-bit']),
('What is the abbreviation for NormalFloat4?', ['NF4']),
('What is quantizing the block scales themselves called?', ['double quantization']),
('Which computation format does the explainer name?', ['BF16','16-bit BrainFloat'])]),
]


def make_item(task, index, prompt, references, **meta):
    return dict(id=f'{task}-{index:03d}', task=task, version='1.0', split='test',
                prompt=prompt, references=references, metadata=meta)


def build():
    DEST.mkdir(parents=True, exist_ok=True)
    rng = random.Random(58)
    arithmetic=[]; seen=set()
    for i in range(200):
        group=i % 4
        while True:
            a,b,c=rng.randint(2,99),rng.randint(2,99),rng.randint(2,19)
            expr=[f'{a} + {b}',f'{a} - {b}',f'{a} * {c}',f'({a} + {b}) * {c}'][group]
            if expr not in seen: seen.add(expr); break
        answer=[a+b,a-b,a*c,(a+b)*c][group]
        prompt=f'Calculate {expr}. You may use a short scratchpad. End with FINAL: followed by only the integer answer.'
        choices=[answer-1,answer,answer+1,answer+10]; rng.shuffle(choices)
        arithmetic.append(make_item('arithmetic',i,prompt,[str(answer)],
            operation=['add','subtract','multiply','two_step'][group], expression=expr,
            group=f'arithmetic-{i:03d}', choices=list(map(str,choices)),gold=choices.index(answer)))
    instructions=[]
    nouns=['river','forest','ocean','garden','cloud','stone','moon','wind','sun','tree']
    for i in range(60):
        noun=nouns[i%10]; kind=i//10
        rules=[{'words':5,'contains':noun}, {'json_keys':['topic','status'],'json_values':{'topic':noun,'status':'ok'}},
               {'lines':3,'prefix':'- ','contains':noun}, {'contains':noun,'forbidden':'blue','words_max':12},
               {'upper':True,'contains':noun.upper(),'words':4}, {'regex':rf'{noun}: [0-9]{{2}}'}][kind]
        prompt=[f'Write exactly five whitespace-separated words about a {noun}. Include the exact word {noun}.',
                f'Return only a JSON object with exactly two keys: topic and status. Set topic to "{noun}" and status to "ok".',
                f'Write exactly three nonempty lines about a {noun}. Begin each line with "- ". Include the exact word {noun}.',
                f'Write at most twelve whitespace-separated words including {noun}. Do not use the word blue.',
                f'Write exactly four whitespace-separated words, all in uppercase, including {noun.upper()}.',
                f'Return only "{noun}: NN", replacing NN with any two decimal digits.'][kind]
        instructions.append(make_item('instructions',i,prompt,[],group=f'template-{kind}',constraints=rules,kind=kind))
    papers=[]
    for stem,questions in QA:
        path=ROOT/'paper/explainers'/f'{stem}.md'; source=path.read_text()
        # Evidence through method only; keep the supplied answer-bearing excerpt inspectable.
        excerpt=source.split('## What they showed')[0]
        for q,refs in questions:
            papers.append(make_item('papers',len(papers),
                f'Use the supplied explainer. Answer the question with only a short phrase, no explanation.\nSOURCE:\n{excerpt}\nQUESTION: {q}',
                refs,group=stem,source=str(path.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                question=q, evidence=excerpt, author='chapter author; not human-verified'))
    manifest={}
    for name,rows in [('arithmetic',arithmetic),('instructions',instructions),('papers',papers)]:
        raw=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)
        (DEST/f'{name}.jsonl').write_text(raw)
        manifest[name]={'file':f'{name}.jsonl','scorer':{'arithmetic':'arithmetic','instructions':'constraints','papers':'normalized'}[name],
                        'version':'1.0','count':len(rows),'sha256':hashlib.sha256(raw.encode()).hexdigest()}
    (DEST/'registry.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:v['count'] for k,v in manifest.items()},sort_keys=True))

if __name__=='__main__': build()
