"""A pretend node of Ink with thirty pretend tokens, in the shape the real answers have, for tests
without the network. `launch(n)` makes a new one. Run it alone to try the app or the terminal on it:
python tests/fake_tokens.py, then OWLORE_RPC=http://127.0.0.1:8961 OWLORE_ETH_USD=1600 owlore check 0x7070707070707070707070707070707070707070"""
import http.server,json,os,threading,time,random,zlib
T='0x7070707070707070707070707070707070707070';D='0x'+'d1'*20;X=['0x'+'a1'*20,'0x'+'a2'*20];FAC='0x8098ed381d8145682618eb2de779db0d06d4050a';PM='0x360e68faccca8ca495c1b759fd9eee466db9fb32';HOOK='0xcc3481b6dbae518fb710447f8b0c6e67302f3fff';Z='0x'+'0'*40
pad=lambda a:'0x'+a[2:].lower().rjust(64,'0'); w=lambda x:'%064x'%(int(x)%2**256); at=64_100_000; T0=time.time(); NEW=[]; LAG=float(os.environ.get('FAKE_CHAIN_LAG','.05'))
L={'L':"0x26633ab9dab6121f715c8424a6748db67d0f0ef6454f2efac0cdf2571e4f3693",'P':"0xdd466e674ea557f56295e2d0218a125ea4b4f0f6f3307b95f85e6110838d6438",'M':"0xf208f4912782fd25c7f114ca3723a2d5dd6f3bcc3ac8db5af63baa85f711d5ec",'T':"0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef",'S':"0x40e9cecb9f5f1f1c5b9c97dec2917b7ee92e57ba5563708daca94dd84ad7112f"}
OLD=['0x%040x'%(0x51000000+i*7919) for i in range(30)]; START={t:at+5_400_000+i*110_000 for i,t in enumerate(OLD)}; START[T]=at
NAMES='Copper Harbor|Night Bus|Tin Parade|Small Moon|Paper Tiger Club|Slow Train|Marble Fox|Lunch Money|Blue Ladder|Velvet Brick|Open Window|Last Penguin|Warm Static|Glass Onion Farm|Quiet Riot Dog|Second Breakfast|Salt Lamp|Tall Ship|Velcro|Orbit Toast|Lazy River|North Pole Taxi|Radio Garden|Pocket Lint|Fern|Moss|Kettle|Anvil|Pebble|Drum'.split('|')
head=lambda: at+9_000_000+int(time.time()-T0)
def keccak(b):
    """What Ethereum calls keccak256: hashlib only has the later standard, which pads otherwise."""
    m=2**64-1; rot=lambda x,n:((x<<n)|(x>>(64-n)))&m if n else x; b=bytearray(b)+b'\1'+bytes(135-len(b)); b[135]|=128; a=[[0]*5 for _ in range(5)]; r=1
    for i in range(17): a[i%5][i//5]=int.from_bytes(b[8*i:8*i+8],'little')
    for _ in range(24):
        c=[a[x][0]^a[x][1]^a[x][2]^a[x][3]^a[x][4] for x in range(5)]; d=[c[x-1]^rot(c[(x+1)%5],1) for x in range(5)]; a=[[v^d[x] for v in a[x]] for x in range(5)]
        x,y,v=1,0,a[1][0]
        for t in range(24): x,y=y,(2*x+3*y)%5; v,a[x][y]=a[x][y],rot(v,(t+1)*(t+2)//2%64)
        for y in range(5): t=[a[x][y] for x in range(5)]; [a[x].__setitem__(y,t[x]^(~t[(x+1)%5]&t[(x+2)%5])) for x in range(5)]
        for j in range(7):
            r=(r<<1)^((r>>7)*0x171)
            if r&2: a[0][0]^=1<<((1<<j)-1)
    return b''.join(a[i][0].to_bytes(8,'little') for i in range(4))
SLOT={}
def slot(t):
    if t not in SLOT: SLOT[t]='0x1e2eaeaf'+keccak(bytes.fromhex(pad(t)[2:])+bytes(31)+b'\6').hex()
    return SLOT[t]
def maker(t):
    """Six of the old tokens have the same maker as another one."""
    if t==T: return D
    i=OLD.index(t) if t in OLD else 100+int(t[-3:],16); return '0x%040x'%(0xd000+(i//3 if i<6 else i))
def who(t):
    me=maker(t); r=random.Random(zlib.crc32(t.encode()) if t!=T else 5)
    if t not in START or t not in [T]+OLD: return [(me,round(r.uniform(.3,1.5),1))],[(('0x%040x'%(0x9100+i)),round(r.uniform(.4,2.6),2)) for i in range(26)]
    team=[(me,3.4),(X[0],4.1),(X[1],9.6)] if t==T or r.random()<.45 else [(me,round(r.uniform(.1,2.5),1))]
    big=[(('0x%040x'%(0x9100+i)),round(r.uniform(.3,7.5 if r.random()<.5 else 3.2),2)) for i in range(17)]; return team,big
def moves(t):
    """(block after the launch, from, to, percent): the creator buys in the launch itself, the friends seconds later, the others after that."""
    team,big=who(t); m=[(0,Z,FAC,100),(0,FAC,PM,100),(0,PM,team[0][0],team[0][1])]+[(2+i,PM,a,v) for i,(a,v) in enumerate(team[1:])]+[(20+i,PM,a,v) for i,(a,v) in enumerate(big)]
    if len(team)>1: m+=[(60,X[1],PM,9.6),(61,'0x%040x'%0x9100,'0x%040x'%0x9101,.2)]+[(70+i,team[0][0],x,.1) for i,x in enumerate(X)]
    return m
U=lambda p:int(round(p*1000))*10**22
def log(a,t,d='',h='0x0',b=at): return {'address':a,'topics':t,'data':'0x'+d,'transactionHash':h,'blockNumber':hex(b)}
def st(x): b=x.encode(); return '0x'+w(32)+w(len(b))+b.hex().ljust(64,'0')
name=lambda t: 'Example' if t==T else NAMES[OLD.index(t)] if t in OLD else 'New '+t[-3:]
allt=lambda: [T]+OLD+[n[0] for n in NEW]
def swaps(t): # thirty trades in the first hour, one two days later; the price of the pool is that of the last
    end=random.Random(zlib.crc32(t.encode())+1).choice([.15,.18,.25,.16,.5,3,1.4]); g=START[t]+20; return [(g+i,5700) for i in range(30)]+([(g+200_000,5700/end**.5)] if g+200_000<=head() else [])
def one(q):
    m,p=q['method'],q['params']; r=None; un=lambda x:'0x'+x[-40:]; no=lambda s:{'jsonrpc':'2.0','id':q['id'],'error':{'code':-32701,'message':s}}
    if m=='eth_blockNumber': r=hex(head())
    elif m=='eth_getBlockByNumber': r={'timestamp':'0x6b2ecc8c'}
    elif m=='eth_getCode': r='0x60806040' if p[0].lower() in allt()+[PM,FAC] else '0x'
    elif m=='eth_getTransactionReceipt': t='0x'+p[0][3:]; r={'from':maker(t),'blockNumber':hex(START[t]),'logs':[log(PM,[L['P'],pad(t),pad(Z),pad(t)],w(0)*2+pad(HOOK)[2:]+w(int(15000*2**96))+w(0))]}
    elif m=='eth_getLogs':
        tp=p[0]['topics']; k=tp[0][0] if isinstance(tp[0],list) else tp[0]; a=p[0]['address']; a=[x.lower() for x in (a if isinstance(a,list) else [a])]; lo,hi=int(p[0]['fromBlock'],16),int(p[0]['toBlock'],16); r=[]
        if hi-lo>=50_000: return no('exceed maximum block range: 50000')
        if k==L['T']: t=a[0]; r=[log(t,[L['T'],pad(f),pad(g)],w(U(v)),'0x1'+t[2:] if i==0 else '0x3%03x'%i+t[5:],START[t]+i) for i,f,g,v in moves(t) if lo<=START[t]+i<=hi]
        elif k==L['S'] and a==[PM]: t=un(tp[1]); r=[log(PM,[L['S'],tp[1]],w(0)*2+w(int(s*2**96))+w(5.3e22)+w(0)*2,b=b) for b,s in swaps(t) if lo<=b<=hi]
        elif k==L['M'] and a==[PM]: t=un(tp[1]); r=[log(PM,[L['M'],tp[1],pad(FAC)],w(-887220)+w(192360)+w(5.3e22)+w(0),b=START[t])] if lo<=START[t]<=hi else []
        elif k==L['L'] and FAC in a:
            tp=tp+[None]*(4-len(tp)); r=[log(FAC,[L['L'],pad(t),pad(t),pad(maker(t))],pad(t)[2:]+pad(HOOK)[2:]+w(0)*3,'0x1'+t[2:],START[t]) for t in allt() if lo<=START[t]<=hi and tp[2] in (None,pad(t)) and tp[3] in (None,pad(maker(t)))]
    elif m=='eth_call':
        d=p[0]['data']; t=p[0]['to'].lower()
        if d=='0x0dfe1681': return no('execution reverted')
        if d.startswith('0x70a08231'): return {'jsonrpc':'2.0','id':q['id'],'result':'0x'+w(250_000e18 if d.endswith('5a'*20) else 1_200e18)}
        pool=next((x for x in allt() if t==PM and d==slot(x)),None)
        r='0x'+w(int(swaps(pool)[-1][1]*2**96)) if pool else {'0x06fdde03':st(name(t)),'0x95d89b41':st(''.join(c for c in name(t).upper() if c.isalpha())[:6]),'0x313ce567':'0x'+w(18),'0x18160ddd':'0x'+w(10**27)}.get(d,'0x'+w(1))
    return {'jsonrpc':'2.0','id':q['id'],'result':r}
def launch(i):
    """A new token in the next block, and five minutes go by at once."""
    global T0
    t='0x%040x'%(0x77000000+i); START[t]=head()+3; NEW.append((t,)); T0-=320; return t
class S(http.server.BaseHTTPRequestHandler):
    def log_message(s,*a): pass
    def do_GET(s): b=launch(len(NEW)).encode(); s.send_response(200); s.send_header('Content-Length',str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_POST(s):
        q=json.loads(s.rfile.read(int(s.headers['Content-Length']))); time.sleep(LAG)
        if random.random()<.05: s.send_response(429); s.send_header('Content-Length','0'); s.end_headers(); return
        b=json.dumps([one(x) for x in q] if isinstance(q,list) else one(q)).encode(); s.send_response(200); s.send_header('Content-Length',str(len(b))); s.end_headers(); s.wfile.write(b)
srv=http.server.ThreadingHTTPServer(('127.0.0.1',8961),S); threading.Thread(target=srv.serve_forever,daemon=True).start()
if __name__=='__main__': time.sleep(1e6)
