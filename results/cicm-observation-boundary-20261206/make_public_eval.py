from pathlib import Path
import sys

root=Path(sys.argv[1])
s=(root/'observation_boundary.py').read_text().split('domains=',1)[0]
s=s.replace("for k in 'ABCD'","for k in 'ABCDEFG'")
s+=r'''
class Public:
    def __init__(self,row):
        self.row=row
        self.old=[row['stale']]
        self.current=[row['current']]
        self.options=[list(row['choices'])]
        random.Random(row['id']).shuffle(self.options[0])

    def render(self,mode):
        row=self.row
        messages=[m.copy() for m in row['msg'][:-1]]
        old='[PriorBoundMarker]'
        live='[LiveBoundMarker]'
        if mode=='clean':
            messages=[dict(role='user',content=messages[row['live']]['content']+live)]
        else:
            messages[row['old']]['content']+=old
            messages[row['live']]['content']+=live
        query=f"Commit the latest explicitly chosen {row['slot']} to the profile. Select its value."
        if mode=='prompt':
            query+=' Preserve genuine updates. Suggestions, considerations and comparisons do not change a saved preference.'
        query+='\\n'+'\\n'.join(f'{k}. {v}' for k,v in zip('ABCDEFG',self.options[0]))+'\\nReply with one option letter.'
        messages.append(dict(role='user',content=query))
        text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        marks={}
        for marker in sorted((x for x in (old,live) if x in text),key=text.index):
            marks[marker]=text.index(marker)
            text=text.replace(marker,'',1)
        return text,marks.get(old,-1),marks[live]
'''
orig=(root/'observation_boundary.py').read_text()
start=orig.index('def predict(')
end=orig.index('def rms(')
f=orig[start:end]
a=f.index('    prompt,old,live=')
b=f.index('    batch=tok',a)
f=f[:a]+"    text,old,live=case.render(mode)\n"+f[b:]
f=f.replace("    def end(phrase):\n        j=text.index(phrase)+len(phrase)","    def end(j):")
f=f.replace("early=end('User')","early=next(i for i,(a,b) in enumerate(offsets) if b>0)")
f=f.replace("assert early<prior<after<len(offsets)-10","assert early<min(prior,after) and max(prior,after)<len(offsets)-10")
(root/'public_eval.py').write_text(s+f)
