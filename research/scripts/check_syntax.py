import re
with open('templates/index.html', 'r') as f:
    html = f.read()
scripts = re.findall(r'<script>(.*?)</script>', html, re.DOTALL)
print(f"Found {len(scripts)} script block(s)")
for i, js in enumerate(scripts):
    opens = js.count('{')
    closes = js.count('}')
    opens_p = js.count('(')
    closes_p = js.count(')')
    opens_b = js.count('[')
    closes_b = js.count(']')
    print(f"Script {i}: braces {opens}/{closes} parens {opens_p}/{closes_p} brackets {opens_b}/{closes_b}")
    lines = js.split('\n')
    long_lines = [(idx+1, len(line)) for idx, line in enumerate(lines) if len(line) > 300]
    if long_lines:
        print(f"  WARNING long lines: {long_lines[:5]}")
    else:
        print(f"  No suspiciously long lines")
