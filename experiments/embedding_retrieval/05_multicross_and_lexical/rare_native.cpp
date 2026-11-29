// Native development prototype for rare-anchor containment. ASCII tokenizer only.
// Input is reference-generated TSV, weights frozen. No arbitrary code execution.
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
using U=uint32_t;using K=uint64_t;
struct Post{U item;float w;};
K key(U kind,U a,U b=0){if(b&&a>b)swap(a,b);return (K(kind)<<60)|(K(a)<<30)|b;}
struct Token{string s;size_t lo,hi;};
const unordered_set<string> stop={"a","an","the","of","to","in","on","at","for","with","from","by","is","are","was","were","be","been","being","has","have","had","it","its","they","them","this","that","these","those","as","and","or","but","then","what","which","who","how","do","does","did","will","would","can","could","should"};
const vector<string> small={"zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"};
const vector<string> tens={"","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"};
bool alpha(char c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||c=='_';}
bool digit(char c){return c>='0'&&c<='9';}
vector<Token> lex(const string&s){vector<Token>t;for(size_t i=0;i<s.size();){size_t b=i;char c=s[i];if(alpha(c)){while(i<s.size()&&(alpha(s[i])||digit(s[i])))++i;}else if(digit(c)){while(i<s.size()&&digit(s[i]))++i;}else if(i+1<s.size()&&s[i+1]=='='&&(c=='='||c=='!'||c=='<'||c=='>'))i+=2;else if(string("-+*/%<>").find(c)!=string::npos)++i;else{++i;continue;}string w=s.substr(b,i-b);for(auto&c:w)if(c>='A'&&c<='Z')c+='a'-'A';t.push_back({w,b,i});}return t;}
struct Index{
 U n=0;float threshold=0;unordered_map<string,U> vocab;vector<bool> num{false};unordered_map<K,vector<Post>> posts;vector<float> score,best;vector<U> touched,seen;unordered_map<string,int> nums;unordered_map<string,int> tensmap;bool skip=false, numeric_pairs=false;size_t visits=0;
 U id(const string&s){auto it=vocab.find(s);if(it!=vocab.end())return it->second;U v=vocab.size()+1;vocab.emplace(s,v);num.push_back(!s.empty()&&all_of(s.begin(),s.end(),digit));return v;}
 U find(const string&s)const{auto it=vocab.find(s);return it==vocab.end()?0:it->second;}
 Index(const string&path){ifstream in(path);if(!in)throw runtime_error("index missing");string l;getline(in,l);istringstream header(l);header>>n>>threshold;score.resize(n);best.resize(n);for(int i=0;i<20;++i)nums[small[i]]=i;for(int i=2;i<10;++i){nums[tens[i]]=i*10;tensmap[tens[i]]=i*10;}
 while(getline(in,l)){auto tab=l.find('\t');string f=l.substr(0,tab);U kind=f[0]=='u'?1:f[0]=='n'?2:3;skip|=kind==3;numeric_pairs|=kind==2;size_t sep=f.find(':',2);U a=id(f.substr(2,sep==string::npos?sep:sep-2));U b=sep==string::npos?0:id(f.substr(sep+1));auto &v=posts[key(kind,a,b)];istringstream st(l.substr(tab+1));string p;while(st>>p){auto s=p.find(':');v.push_back({U(stoul(p.substr(0,s))),stof(p.substr(s+1))});}}
 }
 vector<U> tokens(const string&s)const{auto t=lex(s);vector<U> out;for(size_t i=0;i<t.size();++i){string w=t[i].s;auto x=nums.find(w);if(x!=nums.end()){int v=x->second;if(tensmap.count(w)&&i+1<t.size()){size_t j=i+1;bool sep=false;if(t[j].s=="-"&&j+1<t.size()&&t[j].lo==t[i].hi&&t[j].hi==t[j+1].lo){j++;sep=true;}else if(t[j].lo==t[i].hi+1&&s[t[i].hi]==' ')sep=true;auto q=nums.find(t[j].s);if(sep&&q!=nums.end()&&q->second>0&&q->second<10){v+=q->second;i=j;}}w=to_string(v);}if(!stop.count(w))out.push_back(find(w));}return out;}
 void accumulate(K k){auto it=posts.find(k);if(it==posts.end())return;visits+=it->second.size();for(auto p:it->second){if(score[p.item]==0)touched.push_back(p.item);score[p.item]+=p.w;}}
 void span(const vector<U>&t,size_t start,size_t end){vector<U> u,numbers;vector<K> keys;for(size_t i=start;i<end;++i){U a=t[i];if(!a)continue;u.push_back(a);if(skip)for(size_t j=i+1;j<end&&j<=i+6;++j)if(t[j]&&t[j]!=a)keys.push_back(key(3,a,t[j]));}sort(u.begin(),u.end());u.erase(unique(u.begin(),u.end()),u.end());for(auto a:u){accumulate(key(1,a));if(numeric_pairs&&num[a])numbers.push_back(a);}for(size_t i=0;i<numbers.size();++i)for(size_t j=i+1;j<numbers.size();++j)accumulate(key(2,numbers[i],numbers[j]));if(skip){sort(keys.begin(),keys.end());keys.erase(unique(keys.begin(),keys.end()),keys.end());for(auto k:keys)accumulate(k);}for(U i:touched){if(best[i]==0)seen.push_back(i);best[i]=max(best[i],score[i]);score[i]=0;}touched.clear();}
 vector<U> scan(const string&s){auto t=tokens(s);if(t.size()<=64)span(t,0,t.size());else{size_t i=0;for(;i+64<=t.size();i+=32)span(t,i,i+64);if(i-32!=t.size()-64)span(t,t.size()-64,t.size());}vector<U> out;for(U i:seen){if(best[i]>=threshold)out.push_back(i);best[i]=0;}seen.clear();sort(out.begin(),out.end());return out;}
};
int main(int argc,char**argv){if(argc<3)return 1;Index ix(argv[1]);ifstream in(argv[2]);string l;vector<string> docs;vector<vector<U>> truth;size_t bytes=0;while(getline(in,l)){auto tab=l.find('\t');string q=l.substr(0,tab),p;istringstream ss(q);vector<U> a;while(getline(ss,p,','))if(!p.empty())a.push_back(stoul(p));truth.push_back(move(a));docs.push_back(l.substr(tab+1));bytes+=docs.back().size();}size_t mismatch=0,hits=0;for(size_t i=0;i<docs.size();++i){auto a=ix.scan(docs[i]);hits+=a.size();if(a!=truth[i]){if(mismatch<3)cerr<<"mismatch "<<i<<" got "<<a.size()<<" expected "<<truth[i].size()<<"\n";mismatch++;}}vector<double> rates,mb,us;size_t visits=0,checksum=0;for(int r=0;r<3;++r){ix.visits=0;auto begin=chrono::steady_clock::now();for(int rep=0;rep<12;++rep)for(const auto&s:docs)checksum+=ix.scan(s).size();auto sec=chrono::duration<double>(chrono::steady_clock::now()-begin).count();rates.push_back(docs.size()*12/sec);mb.push_back(bytes*12/sec/1e6);us.push_back(sec*1e6/(docs.size()*12));visits=ix.visits;}sort(rates.begin(),rates.end());sort(mb.begin(),mb.end());sort(us.begin(),us.end());cout<<"{\"items\":"<<ix.n<<",\"docs\":"<<docs.size()<<",\"bytes\":"<<bytes<<",\"index_features\":"<<ix.posts.size()<<",\"candidate_mismatches\":"<<mismatch<<",\"candidate_hits\":"<<hits<<",\"median_docs_per_s\":"<<rates[1]<<",\"median_MB_per_s\":"<<mb[1]<<",\"median_us_per_doc\":"<<us[1]<<",\"mean_posting_visits\":"<<double(visits)/(docs.size()*12)<<",\"checksum\":"<<checksum<<"}\n";return mismatch?2:0;}
