// Standalone synthetic-only retrieval prototype. Not corpus-assay integration.
// Compile: g++ -O3 -march=native -std=c++17 native.cpp -o native
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
constexpr size_t D=128;
constexpr double TAU=.82;
using Vec=array<double,D>;
struct Feature { size_t i; double sign; };
uint64_t hash_key(const string& s){uint64_t h=14695981039346656037ULL; for(unsigned char c:s){h^=c;h*=1099511628211ULL;} return h;}
Feature feature(const string& s){auto h=hash_key(s);return {h%D,h>>63?1.:-1.};}
bool letter(char c){return c>='a'&&c<='z';} bool digit(char c){return c>='0'&&c<='9';}
vector<string> lines(const string& p){ifstream f(p);if(!f)throw runtime_error("cannot read synthetic fixture: "+p);vector<string> out;string s;while(getline(f,s))out.push_back(s);return out;}
struct Encoder {
 unordered_map<string,string> aliases; unordered_set<string> stop;
 Feature lookup(const string& key){return feature(key);}
 Vec span(const vector<string>& ts,size_t a,size_t z){Vec v{};string prev;bool has_prev=false;for(size_t i=a;i<z;++i){const auto& raw=ts[i];if(stop.count(raw))continue;auto it=aliases.find(raw);const string& t=it==aliases.end()?raw:it->second;auto u=lookup("u:"+t);v[u.i]+=u.sign*(digit(t[0])?1.3:1.);if(has_prev){auto b=lookup("b:"+prev+" "+t);v[b.i]+=.25*b.sign;}prev=t;has_prev=true;}double n=0;for(double x:v)n+=x*x;if(n>0){n=sqrt(n);for(auto &x:v)x/=n;}return v;}
 vector<Vec> document(const string& raw){string s=raw;for(char& c:s)if(c>='A'&&c<='Z')c+='a'-'A';vector<Vec> out;vector<string> ts;
 auto flush=[&](){if(ts.empty())return;if(ts.size()<=24)out.push_back(span(ts,0,ts.size()));else{size_t last=0;for(size_t i=0;i+24<=ts.size();i+=12){out.push_back(span(ts,i,i+24));last=i;}if(last!=ts.size()-24)out.push_back(span(ts,ts.size()-24,ts.size()));}ts.clear();};
 for(size_t i=0;i<s.size();){char c=s[i];if(c=='.'||c=='!'||c=='?'||c==';'||c=='\n'){flush();++i;}else if(letter(c)||digit(c)){size_t start=i;if(letter(c)){while(i<s.size()&&letter(s[i]))++i;}while(i<s.size()&&digit(s[i]))++i;ts.emplace_back(s.substr(start,i-start));}else if(c=='+'||c=='-'||c=='*'||c=='/'||c=='='||c=='<'||c=='>'){ts.emplace_back(1,c);++i;}else ++i;}
 flush();if(out.empty())out.emplace_back();return out;}
};
struct Index {
 vector<Vec> vectors;vector<size_t> owner;array<vector<pair<size_t,double>>,D> post;size_t items=0;
 void add(const vector<Vec>& vs){for(const auto& v:vs){size_t j=vectors.size();vectors.push_back(v);owner.push_back(items);for(size_t k=0;k<D;++k)if(v[k]!=0)post[k].emplace_back(j,v[k]);}++items;}
 // Exact dot-threshold retrieval for sparse coordinate vectors. Accumulate signed
 // contributions; don't drop negative terms or prune on partial scores. A pair with
 // no shared nonzero coordinates has score zero and cannot meet a positive threshold.
 vector<size_t> query(const vector<Vec>& qs,bool sparse){vector<uint8_t> hit(items,0);vector<double> sums(vectors.size());for(const auto& q:qs){if(sparse){fill(sums.begin(),sums.end(),0.);for(size_t k=0;k<D;++k)if(q[k]!=0)for(auto [j,w]:post[k])sums[j]+=q[k]*w;for(size_t j=0;j<sums.size();++j)if(sums[j]>=TAU)hit[owner[j]]=1;}else{for(size_t j=0;j<vectors.size();++j){double dot=0;for(size_t k=0;k<D;++k)dot+=q[k]*vectors[j][k];if(dot>=TAU)hit[owner[j]]=1;}}}vector<size_t> ids;for(size_t j=0;j<items;++j)if(hit[j])ids.push_back(j);return ids;}
};
int main(int argc,char**argv){if(argc!=2 && argc!=3){cerr<<"usage: native generated_fixture_dir [2048|8192]\n";return 2;}bool expanded=argc==3;string root=argv[1];if(lines(root+"/SYNTHETIC_ONLY")!=vector<string>{"corpus-assay-semantic-dev-fixture-v1"})throw runtime_error("synthetic fixture marker required");if(expanded && string(argv[2])!="2048" && string(argv[2])!="8192")throw runtime_error("supported synthetic scale: 2048 or 8192");Encoder enc;for(const auto& x:lines(root+"/aliases.tsv")){auto t=x.find('\t');if(t==string::npos)throw runtime_error("bad aliases");enc.aliases.emplace(x.substr(0,t),x.substr(t+1));}for(const auto& x:lines(root+"/stop.txt"))enc.stop.insert(x);auto items=lines(expanded?root+"/items_"+argv[2]+".txt":root+"/items.txt"),docs=lines(root+"/docs.txt"),refs=lines(root+"/candidates.txt");if(refs.size()!=docs.size())throw runtime_error("fixture rows differ");Index ix;auto begin=chrono::steady_clock::now();for(auto& item:items)ix.add(enc.document(item));double build=chrono::duration<double>(chrono::steady_clock::now()-begin).count();size_t bytes=0;for(auto& d:docs)bytes+=d.size();for(size_t i=0;i<docs.size();i+=(expanded?47:1)){vector<size_t> expected;istringstream ss(refs[i]);size_t v;while(ss>>v)expected.push_back(v);auto q=enc.document(docs[i]);if(expanded?(ix.query(q,true)!=ix.query(q,false)):(ix.query(q,true)!=expected||ix.query(q,false)!=expected)){cerr<<"parity error at row "<<i<<"\n";return 1;}}size_t postings=0;for(auto& p:ix.post)postings+=p.size();cout<<"{\n  \"native_python_candidate_parity\": "<<(expanded?"null":"true")<<",\n  \"native_dense_sparse_parity\": true,\n  \"parity_docs\": "<<(expanded?(docs.size()+46)/47:docs.size())<<",\n  \"documents\": "<<docs.size()<<",\n  \"benchmark_items\": "<<items.size()<<",\n  \"benchmark_spans\": "<<ix.vectors.size()<<",\n  \"postings\": "<<postings<<",\n  \"index_build_seconds\": "<<build<<",\n  \"input_bytes\": "<<bytes<<",\n  \"threads\": 1";for(bool sparse:{false,true}){if(expanded&&!sparse)continue;vector<double> times;size_t total=0;for(int r=0;r<3;++r){total=0;auto st=chrono::steady_clock::now();for(auto& d:docs)total+=ix.query(enc.document(d),sparse).size();times.push_back(chrono::duration<double>(chrono::steady_clock::now()-st).count());}sort(times.begin(),times.end());cout<<",\n  \""<<(sparse?"sparse":"dense")<<"\": {\"seconds\": "<<times[1]<<", \"docs_per_second\": "<<docs.size()/times[1]<<", \"MB_per_second\": "<<bytes/1e6/times[1]<<", \"candidate_pairs\": "<<total<<"}";}cout<<"\n}\n";}
