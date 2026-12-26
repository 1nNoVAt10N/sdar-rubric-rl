"""CPU-only Math-Verify service. One JSON pair [response, gold] per line.
Only an explicit final answer reaches the math parser. No access to trainer state.
"""
import functools
import json
import logging
import os
import re
import sys
from importlib.metadata import version

BOX = re.compile(r'\\(?:boxed|fbox)\b')
ANSWER = re.compile(r'<answer\s*>', re.I)
CLOSE = re.compile(r'</answer\s*>', re.I)
FINAL = re.compile(r'\b(?:the\s+)?(?:final\s+)?(?:answer|result|solution)(?:\s+(?:to|for)\s+[^.\n:]{1,65}?)?\s*(?:is\b|:|=)\s*|(?:最终答案|答案|结果)\s*(?:是|为|[:：])\s*', re.I)
def clean(s):
    s = s.strip().replace('−','-').replace('\u00a0',' ').strip()
    s = s.rstrip('。，。;').strip()
    if s.endswith('.') and not s.endswith('..'): s = s[:-1].rstrip()
    for lo,hi in [('$$','$$'),('$','$'),(r'\[',r'\]'),(r'\(',r'\)'),('**','**')]:
        if s.startswith(lo) and s.endswith(hi) and len(s)>len(lo)+len(hi)-1:
            s=s[len(lo):-len(hi)].strip()
    return s

def candidate(s):
    s=clean(s)
    if not s or len(s)>1200 or re.search(r'(?<!\\)\$|'+r'`|</?\w|\\(?:boxed|fbox)\b|\\(?:dots|ldots)\s*$|\.{2,}$|(?:[+\-*/=^_\\]|\\(?:cdot|times|frac|sqrt))\s*$',s):return None
    if re.search(r'\b(?:or|alternatively)\b',s.replace(r'\text{ or }',','),re.I):return None
    depth=0
    for i,c in enumerate(s):
        if i and s[i-1]=='\\':continue
        if c=='{':depth+=1
        if c=='}':depth-=1
        if depth<0:return None
    if depth or len(re.findall(r'\\begin\{',s))!=len(re.findall(r'\\end\{',s)):return None
    return s

def boxes(s):
    parts=[]
    for marker in BOX.finditer(s):
        i=marker.end()
        while i<len(s) and s[i].isspace():i+=1
        if i>=len(s) or s[i]!='{':return None
        depth=1
        for j in range(i+1,len(s)):
            if s[j-1]=='\\' and (j<2 or s[j-2]!='\\'):continue
            if s[j]=='{':depth+=1
            if s[j]=='}':depth-=1
            if depth==0:break
        if depth:return None
        v=candidate(s[i+1:j])
        if not v or (parts and parts[-1]!=v):return None
        parts.append(v)
    if not parts:return None
    tail=s[j+1:]
    # Reject fragments that explicitly start another result or contradict the box.
    if FINAL.search(tail) or re.search(r'\b(?:instead|actually|correction)\b|^[\$\.\s,;]*(?:=|or\b|but(?!\s+not\b))|<answer',tail,re.I):return None
    return parts[-1]

def extract_answer(text):
    if not isinstance(text,str) or not text.strip():return None
    fence=chr(96)*3
    bits=text.split(fence)
    if len(bits)%2==0:return None
    s='\n'.join(bits[::2]).strip()
    if not s:return None
    regions=ANSWER.split(s)
    if len(regions)>2:
        # Ignore a repeated start tag only if it interrupts a derivation.
        for prior in regions[1:-1]:
            if BOX.search(prior) or CLOSE.search(prior) or FINAL.search(prior):return None
            if prior.strip() and not ('\n' in prior.strip() or '<reasoning>' in prior):return None
        regions=[regions[0],regions[-1]]
    scoped=len(regions)==2
    if scoped:
        ends=CLOSE.split(regions[-1])
        if len(ends)>2 or (len(ends)>1 and ends[1].strip(' \n\t.。')!=''):return None
        s=ends[0].strip()
        if not s:return None
    else:
        # A closed reasoning section by itself is not a final answer. However, a
        # terminal box following an unclosed opening tag can be a clear result.
        # Let D06, not D01, handle malformed reasoning/answer tag formatting.
        if re.search(r'</reasoning\s*>',s,re.I):
            s=re.split(r'</reasoning\s*>',s,flags=re.I)[-1].strip()
        elif re.search(r'<reasoning\s*>',s,re.I):
            if not BOX.search(s) or not re.search(r'\}[\s.$。]*(?:\\\]|\\\))?[\s.$。]*$',s):
                return None
        s=re.sub(r'(?:</answer>\s*)+$','',s,flags=re.I).strip()
        if not s:return None
    if BOX.search(s):
        # Only a new explicit answer region takes priority over earlier workings.
        return boxes(s)
    final=list(FINAL.finditer(s))
    if final:
        # Accept the final mathematical statement, without scanning earlier equations.
        s=s[final[-1].end():].strip()
        if not s or len(final)>1:return None
    elif not scoped:
        # A concise standalone result is allowed. A worked derivation is not an answer.
        if '\n' in s or '=' in s or len(s)>160 or re.search(r'(?<!\\)\b[A-Za-z]{2,}\b',s):return None
    if '\n' in s and r'\begin{' not in s and not (s.startswith(('$$',r'\[')) and s.endswith(('$$',r'\]'))):return None
    # Only accept short, final mathematical content, optionally followed by a unit.
    unit=re.fullmatch(r'(\$[^$]+\$|[+-]?\d+(?:\.\d+)?)\s+(?:dollars?|USD|units?|degrees?|cm|m|kg|feet|inches|minutes?|hours?|ways)\.?',s,re.I)
    if unit:s=unit[1]
    if re.search(r'\b(?:first|calculate|consider|substitute|find|given|need|let|evaluate|therefore|we|so|since|using|then)\b',s,re.I):return None
    return candidate(s)

def serve():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert version("math-verify") == "0.9.0"
    from math_verify import LatexExtractionConfig, parse, verify
    from math_verify.errors import TimeoutException
    import sympy.tensor.tensor  # warm cold filesystem imports before applying deadlines
    import sympy.simplify
    import resource
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    logging.disable(logging.CRITICAL)
    latex = [LatexExtractionConfig()]

    @functools.lru_cache(maxsize=4096)
    def parse_one(v):
        # Use only the isolated expression. Do not search a derivation for numbers.
        values = parse('$'+v+'$', extraction_config=latex, fallback_mode='first_match',
                       parsing_timeout=3, raise_on_error=True)
        # Use the native normalized-text comparison only if there is no symbolic parse.
        return [values[0]] if values else []

    def compare(pred, gold):
        if not pred:
            return 'no_final'
        # Math-Verify sometimes strips the left side of an equality. A list of
        # guesses or a contradictory numeric equation is not a scalar answer.
        if '=' in pred and '=' not in gold and not re.fullmatch(r'[A-Za-z]{1,4}\s*=\s*[^=]+',pred):
            return 'ambiguous'
        try:
            gold = clean(gold)
            # Treat clock labels as text. 05:00 is not a ratio with zero denominator.
            if re.fullmatch(r'\d{1,2}:\d\d(?::\d\d)?(?:\\text\{[ap]\.m\.\})?',re.sub(r'\s+|\\!', '',gold)):
                a, b = ([re.sub(r'\s+|\\!', '',v)] for v in (gold,pred))
            else:
                a, b = parse_one(gold), parse_one(pred)
            if not a or not b:
                return 'unparsed'
            match = verify(a, b, strict=True, float_rounding=12, timeout_seconds=3, raise_on_error=True)
            return 'yes' if match else 'no'
        except TimeoutException:
            return 'timeout'
        except (MemoryError, ImportError):
            raise
        except Exception:
            return 'unparsed'

    assert compare(r'2\sqrt{2}',r'\sqrt{8}') == 'yes'
    assert compare('5','6') == 'no'
    print('math-verify 0.9.0 ready', flush=True)
    for line in sys.stdin:
        response,gold = json.loads(line)
        if not isinstance(gold,str) or not gold.strip():
            raise ValueError('Missing reference')
        pred = extract_answer(response)
        print(json.dumps({'prediction':pred, 'verdict':compare(pred,gold)}),flush=True)

if __name__ == '__main__':
    serve()
