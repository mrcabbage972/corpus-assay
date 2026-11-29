"""Conservative Python alpha-fingerprint experiment (standalone functions only).
AST parsing only for candidate inputs. Never execute corpus code.
A matching fingerprint indicates syntax/alpha-equivalence, not proven copying.
"""
import ast, collections, copy, hashlib, io, json, random, tokenize
from pathlib import Path
import synth

class Unsupported(ValueError):pass
class Canon(ast.NodeTransformer):
    # Restrict scope complexity rather than silently normalizing global names,
    # dynamic name lookups, keyword argument names or ambiguous binders.
    forbidden=(ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda,ast.Global,ast.Nonlocal,ast.Import,ast.ImportFrom,ast.NamedExpr,ast.With,ast.AsyncWith,ast.Try,ast.Match,ast.Delete)
    reflect={'locals','globals','eval','exec','vars','getattr','setattr','delattr','__import__','compile'}
    def __init__(self,prefix='_v',fn='__function__'):
        self.prefix=prefix;self.fn=fn;self.scopes=[];self.n=0
    def fresh(self):
        s=f'{self.prefix}{self.n}';self.n+=1;return s
    def bind(self,name):
        scope=self.scopes[-1]
        if name not in scope:scope[name]=self.fresh()
    def local_binders(self,body):
        def walk(n):
            if isinstance(n,(ast.ListComp,ast.SetComp,ast.DictComp,ast.GeneratorExp)):return
            if isinstance(n,ast.FunctionDef):raise Unsupported('nested function')
            if isinstance(n,self.forbidden):raise Unsupported(type(n).__name__)
            if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store):self.bind(n.id)
            for c in ast.iter_child_nodes(n):walk(c)
        for n in body:walk(n)
    def visit_Name(self,n):
        if n.id in self.reflect:raise Unsupported('dynamic name lookup')
        for scope in reversed(self.scopes):
            if n.id in scope:n.id=scope[n.id];break
        return n
    def visit_FunctionDef(self,n):
        if self.scopes:raise Unsupported('nested function')
        a=n.args
        if n.decorator_list or n.returns or n.type_comment or a.defaults or a.kw_defaults or a.vararg or a.kwarg or a.kwonlyargs or any(x.annotation for x in a.posonlyargs+a.args):raise Unsupported('complex signature')
        self.scopes.append({});n.name=self.fn
        for arg in a.posonlyargs+a.args:self.bind(arg.arg);arg.arg=self.scopes[-1][arg.arg]
        self.local_binders(n.body);n.body=[self.visit(x) for x in n.body];self.scopes.pop();return n
    def visit_comp(self,n):
        # Each generator iterable is evaluated before binding that generator's
        # target. Comprehension targets are scoped separately from outer locals.
        self.scopes.append({})
        for g in n.generators:
            if g.is_async:raise Unsupported('async comp')
            g.iter=self.visit(g.iter)
            for v in ast.walk(g.target):
                if isinstance(v,ast.Name) and isinstance(v.ctx,ast.Store):self.bind(v.id)
            g.target=self.visit(g.target);g.ifs=[self.visit(x) for x in g.ifs]
        if isinstance(n,ast.DictComp):n.key=self.visit(n.key);n.value=self.visit(n.value)
        else:n.elt=self.visit(n.elt)
        self.scopes.pop();return n
    visit_ListComp=visit_SetComp=visit_DictComp=visit_GeneratorExp=visit_comp
    def generic_visit(self,n):
        if isinstance(n,self.forbidden):raise Unsupported(type(n).__name__)
        return super().generic_visit(n)

def canonical(src,prefix='_v',fn='__function__'):
    # Bound the prototype parser workload. Production integration needs its own
    # resource limits, language/scope tests and collision-safe serialization.
    if len(src)>16384:raise Unsupported('too long')
    root=ast.parse(src)
    if len(root.body)!=1 or not isinstance(root.body[0],ast.FunctionDef):raise Unsupported('not single function')
    # Root name references (recursion, aliases) are excluded, not renamed.
    name=root.body[0].name
    if any(isinstance(n,ast.Name) and n.id==name for n in ast.walk(root)):raise Unsupported('root name referenced')
    # Canonical identifiers must not collide with original external names.
    if any(isinstance(n,ast.Name) and (n.id.startswith(prefix) or n.id==fn) for n in ast.walk(root)):raise Unsupported('reserved identifier')
    return Canon(prefix,fn).visit(root)

def fingerprint(src):return hashlib.sha256(ast.dump(canonical(src),include_attributes=False).encode()).hexdigest()
def tok(src):return [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type not in (tokenize.NEWLINE,tokenize.NL,tokenize.INDENT,tokenize.DEDENT,tokenize.COMMENT,tokenize.ENDMARKER,tokenize.ENCODING)]
def grams(t,n=13):return set(zip(*(t[i:] for i in range(n))))
def normgrams(s,n=13):return grams(tok(ast.unparse(canonical(s))),n)

def main():
    raw,_=synth.generate();rows=[r for r in raw['development'] if r['schema'].startswith('code')];anchors=[r['anchor'] for r in rows];rawg=[grams(tok(s)) for s in anchors];normg=[normgrams(s) for s in anchors];fp=[fingerprint(s) for s in anchors];rng=random.Random(2201)
    # Each positive is a consistent alpha rename plus formatting/comment change.
    # Negatives preserve syntax except changed numeric literal or arithmetic op.
    counts=collections.defaultdict(lambda:collections.Counter());examples=[]
    for i,a in enumerate(anchors):
        pos=ast.unparse(canonical(a,prefix='renamed_local_',fn='solution'))+'\n# generated reformatted snippet\n'
        tree=ast.parse(pos); constants=[n for n in ast.walk(tree) if isinstance(n,ast.Constant) and type(n.value) is int];rng.choice(constants).value+=1;neg=ast.unparse(tree)
        tree2=ast.parse(pos);node=next(n for n in ast.walk(tree2) if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Sub)));node.op=ast.Sub() if isinstance(node.op,ast.Add) else ast.Add();negop=ast.unparse(tree2)
        # Existing rewrite variants have stronger transformations than alpha renames.
        for label,s in [('alpha_rename',pos),('changed_number',neg),('changed_operator',negop)]+[(f'rewrite_{v["style"]}',v['positive']) for v in rows[i]['variants']]:
            counts[label]['n']+=1;rg=grams(tok(s));counts[label]['raw13_origin']+=int(len(rg&rawg[i])>=3);counts[label]['raw13_any']+=int(any(len(rg&g)>=3 for g in rawg));
            try:ng=normgrams(s);h=fingerprint(s);counts[label]['supported']+=1;counts[label]['alpha13_origin']+=int(len(ng&normg[i])>=3);counts[label]['alpha13_any']+=int(any(len(ng&g)>=3 for g in normg));counts[label]['ast_origin']+=int(h==fp[i]);counts[label]['ast_any']+=int(h in fp)
            except (Unsupported,SyntaxError,RecursionError):pass
        if i<2:examples.append({'anchor':a,'alpha_rename':pos,'changed_number':neg,'changed_operator':negop})
    r={'items':len(anchors),'unique_fingerprints':len(set(fp)),'counts':dict(counts),'examples':examples};Path('code_results.json').write_text(json.dumps(r,indent=2));print(json.dumps(r['counts'],indent=2))
if __name__=='__main__':main()
