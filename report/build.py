"""Rebuild from the repository root with Python 3.12 and reportlab 5.2.0."""
from pathlib import Path
import json
from html import escape
import pandas as pd
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

base=Path('report')
e=Path('data/eval')
d=pd.read_csv(e/'results.csv',keep_default_na=False)
test=d[d.split=='test']
b,g=[test[test.arm==a] for a in ('baseline','graph')]
assert len(test)==48 and b.correct.sum()==8 and g.correct.sum()==15
def trace(cid):
    return [json.loads(x) for x in (e/'raw'/f'{cid}-graph.jsonl').read_text().splitlines()]
W,H=A4
L,R=47,W-47
width=R-L
navy='#102D45'; ink='#203A4C'; teal='#007569'; blue='#3F6295'; grey='#496372'
light='#EAF4F1'; rule='#CFDDE0'; orange='#A44422'; pale='#F1F5F7'; white='#FFFFFF'
fonts=Path('/System/Library/Fonts/Supplemental')
for name,mac,linux in [('A','Arial','LiberationSans-Regular'),('B','Arial Bold','LiberationSans-Bold'),('G','Georgia','LiberationSerif-Regular')]:
    path=fonts/(mac+'.ttf')
    if not path.exists():path=Path('/usr/share/fonts/truetype/liberation2')/(linux+'.ttf')
    pdfmetrics.registerFont(TTFont(name,str(path)))
pdfmetrics.registerFontFamily('A',normal='A',bold='B')
c=Canvas(str(base/'Market_Movement_Investigation_Agents.pdf'),pagesize=A4,pageCompression=1)
c.setTitle('Market Movement Investigation Agents | Generative AI project 4')
teamfile=base/'team.json'
team=json.loads(teamfile.read_text()) if teamfile.exists() else []
c.setAuthor(', '.join(name for name,_ in team))
c.setCreator('Project 4 | ReportLab')
c.setSubject('Paired evaluation of a local LangGraph equity investigation workflow')
url='https://github.com/Rochdy-max/market-movement-investigation-agents'
def rect(x,y,w,h,fill):
    c.setFillColor(HexColor(fill));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def line(x,y,x2,y2,col=rule,w=.65):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,H-y,x2,H-y2)
def label(x,y,t,size=10,font='A',color=ink,align='left'):
    t=str(t);c.setFillColor(HexColor(color));c.setFont(font,size)
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,H-y,t)
    if align=='left' and x+pdfmetrics.stringWidth(t,font,size)>R+1:print('wide',page,t)
def para(y,t,x=L,w=width,size=10.6,lead=15.4,col=ink,font='A',limit=None):
    p=Paragraph(t,ParagraphStyle('p',fontName=font,fontSize=size,leading=lead,textColor=HexColor(col)))
    _,h=p.wrap(w,H)
    p.drawOn(c,x,H-y-h)
    if y+h>(limit or 785):print('overflow',page,y+h,limit,t[:45])
    return y+h
def title(y,t):
    label(L,y,t,15,'B',navy)
def cap(y,t):
    para(y,t,size=9,lead=12.4,col=grey)
def section(n,tag,heading):
    global page
    page=n
    if n>1:c.showPage()
    c.bookmarkPage('p'+str(n));c.addOutlineEntry(heading,'p'+str(n))
    rect(L,29,9,9,teal);label(L+16,37,'GENERATIVE AI     /     PROJECT 04',8.4,'B',navy)
    label(R,37,tag.upper(),8.4,'B',teal,'right')
    line(L,49,R,49);line(L,797,R,797)
    label(L,815,'Market Movement Investigation Agents',8.5,'B',grey)
    label(R,815,f'{n:02d}   /   09',8.5,'B',grey,'right')
    if n>1:label(L,92,heading,25,'G',navy)
def box(y,head,body,h=78):
    rect(L,y,width,h,light);rect(L,y,3,h,teal)
    label(L+14,y+20,head,10,'B',teal)
    para(y+28,body,L+14,width-28,10.2,14.2,limit=y+h-4)
def table(y,heads,rows,cols,rh=24):
    for i,vals in enumerate([heads]+rows):
        yy=y+i*rh
        rect(L,yy,width,rh,navy if i==0 else pale if i%2 else white)
        for j,(v,x) in enumerate(zip(vals,cols)):
            label(L+x,yy+rh*.66,v,9.5,'B' if not i or j==0 else 'A',white if not i else ink)
    line(L,yy+rh,R,yy+rh)
def key(x,y,color,name):
    rect(x,y-8,9,9,color);label(x+14,y,name,9,'B',grey)
def pairs(y,rows):
    key(L,y,blue,'Single call');key(L+101,y,teal,'LangGraph')
    for i,(name,v1,v2,total) in enumerate(rows):
        yy=y+19+i*46
        label(L,yy+16,name,10,'B')
        for j,(v,col) in enumerate([(v1,blue),(v2,teal)]):
            x=L+162;top=yy+15*j
            rect(x,top,280,10,pale);rect(x,top,280*v/total,10,col)
            label(R,top+9,f'{v} / {total}',9.5,'B',col,'right')
section(1,'Research report','Market Movement Investigation Agents')
rect(0,66,W,174,navy)
label(L,100,'LOCAL INFERENCE     /     SYNTHETIC EURONEXT PORTFOLIO',9,'B','#8BDECB')
label(L,147,'Market Movement',35,'G',white)
label(L,189,'Investigation Agents',35,'G',white)
label(L,218,'A paired evaluation of single-call and multi-agent explanations',12,'A',white)
if team:label(L,256,'   ·   '.join(name for name,_ in team),9,'B',teal)
title(281,'Abstract')
para(291,"A portfolio analyst must distinguish a market move from company news, a faulty quote or a lack of evidence. This study compares a single Qwen3 call with a LangGraph workflow that checks data quality, collects evidence and verifies the explanation. Both use local inference and the same quantitative alerts. The evaluation covers 36 annotated synthetic cases, including 24 reserved for testing.",limit=380)
para(381,"The workflow made 15 correct test decisions, compared with eight for the single call. Most of the gain came from identifying data faults, handling outages and declining unsupported explanations. On the 12 cases requiring an economic cause, the workflow named three correctly and the single call named four. The distinction matters for analysts who need a reliable explanation as well as a safe response.",limit=470)
title(488,'Which decisions improved?')
pairs(511,[('All test decisions',8,15,24),('Economic causes',4,3,12),('Operational cases',3,11,11)])
cap(668,'Figure 1. Correct decisions within each group. Operational cases include faults, outages and expected uncertainty. Both methods also correctly ignored one normal session. Source: paired test outputs [1].')
box(715,'Research question','Can verification improve the reliability of daily investigations without discarding useful explanations? The results support closer analyst review, especially for broad market and sector movements.',70)

section(2,'Data & detection','From prices to investigation candidates')
para(111,'The synthetic universe contains 12 Paris-listed equities across energy, financials, healthcare and technology, with a simulated CAC 40 benchmark. Prices, volumes and corporate actions cover 2019–2024. The local snapshot also includes timestamped fictional news. SQLite stores portfolio weights, investigation reports and review decisions [2].',limit=184)
title(207,'A loss concentrated in one holding')
from mmia.data.universe import UNIVERSE
p=pd.read_csv('data/snapshots/v1/prices.csv').pivot(index='date',columns='ticker',values='adj').loc[:'2023-10-27'].tail(60)
w=pd.Series({row['ticker']:row['weight'] for row in UNIVERSE})
ret=p.pct_change(fill_method=None)
series=pd.DataFrame({'Portfolio':ret[w.index].mul(w).sum(axis=1,min_count=12),'CAC 40':ret['^FCHI']})
series.iloc[0]=0
assert not series.isna().any().any()
indexed=(1+series).cumprod()*100
key(L,230,teal,'Portfolio');key(L+92,230,blue,'CAC 40')
import math
lo=math.floor(indexed.min().min());hi=math.ceil(indexed.max().max())
X=lambda i:L+32+i*(width-48)/59
Y=lambda v:352-103*(v-lo)/(hi-lo)
for v in range(lo,hi+1,2):
    line(X(0),Y(v),R,Y(v));label(L+24,Y(v)+3,v,8.5,'A',grey,'right')
for k,color in zip(indexed,[teal,blue]):
    vals=indexed[k].tolist()
    for i in range(1,len(vals)):line(X(i-1),Y(vals[i-1]),X(i),Y(vals[i]),color,1.9)
    c.setFillColor(HexColor(color));c.circle(X(59),H-Y(vals[-1]),3,stroke=0,fill=1)
for i in [0,15,30,45,59]:label(X(i),368,pd.Timestamp(p.index[i]).strftime('%d %b'),8.5,'A',grey,'center')
cap(381,'Figure 2. Adjusted closes, indexed to 100 over 60 sessions ending 27 October 2023. The simulation rebalances daily to fixed weights and excludes transaction costs. Source: frozen snapshot [2].')
para(421,'On the final day, the portfolio lost 1.82% while the benchmark gained 0.19%. Sanofi fell 19.38%. Its 12% portfolio weight translated to a contribution of −232.51 basis points. Gains elsewhere offset part of that loss. This example motivates checking individual securities even when the index is quiet.',limit=496)
title(517,'A statistical gate before inference')
para(532,'The daily return is the adjusted close divided by the preceding adjusted close, minus one. Any signal below can open an investigation. The detector also flags missing sessions and stale prices with zero volume. No language model participates in this decision.',limit=593)
table(601,['Signal','Reference history','Trigger'],[
['Absolute return','Previous session','Above 5%'],
['Robust volatility','20-session rolling scale','Absolute score above 3'],
['Trailing Hampel','20 prior returns, median and MAD','Score above 3.5'],
['Market residual','Up to 250 prior sessions','Absolute score above 4'],
['Market + sector residual','Index and other sector members','Absolute score above 4']], [9,151,350],23)
cap(750,'Table 1. MAD denotes median absolute deviation. The trailing Hampel window replaces the centered P18 filter, which could use subsequent prices. Only two peers represent each sector after excluding the target.')

section(3,'System design','How the agents share evidence')
para(112,'One LangGraph invocation investigates one flagged security. Seven nodes share a typed state containing the observation date, cutoff, detector output, hypotheses, source records and verification history. Only the synthesis node calls a language model. The other nodes apply rules or queue the draft [3].',limit=181)
def node(x,y,w,text,sub,color=navy):
    rect(x,y,w,42,color)
    label(x+w/2,y+17,text,10,'B',white,'center')
    label(x+w/2,y+32,sub,8.5,'A',white,'center')
def arrow(points,color=grey):
    for (x,y),(xx,yy) in zip(points,points[1:]):line(x,y,xx,yy,color,1.3)
    a=math.atan2(yy-y,xx-x)
    for ang in [a+.55,a-.55]:line(xx,yy,xx-6*math.cos(ang),yy-6*math.sin(ang),color,1.3)
rect(L,188,width,378,pale)
node(62,202,135,'Snapshot + SQLite','Prices, news, positions')
node(230,202,135,'Quantitative gate','One flagged equity')
node(398,202,135,'1   Data quality','Validate the quote',teal)
arrow([(197,223),(230,223)]);arrow([(365,223),(398,223)])
node(398,287,135,'2   Market','Index component',teal)
node(230,287,135,'3   Sector','Peer component',teal)
node(62,287,135,'4   Issuer news','Time-filtered sources',teal)
arrow([(465,244),(465,287)]);label(474,269,'Usable',8,'B',teal)
arrow([(398,308),(365,308)]);arrow([(230,308),(197,308)])
node(62,385,135,'5   Synthesis','Qwen3 or local rules',blue)
node(230,385,135,'6   Verification','Claims and citations',blue)
node(398,385,135,'7   Human review','Queue a draft',blue)
arrow([(130,329),(130,385)]);arrow([(197,406),(230,406)]);arrow([(365,406),(398,406)])
arrow([(523,244),(540,244),(540,360),(174,360),(174,385)],orange)
arrow([(465,329),(465,360)],orange)
label(206,352,'Confirmed fault or tool outage → local rules'.replace('→','/'),8.7,'B',orange)
arrow([(298,427),(298,458),(130,458),(130,427)],orange)
label(214,474,'Failed check · one revision',9,'B',orange,'center')
arrow([(465,427),(465,493)])
node(398,493,135,'Streamlit + SQLite','Decision history')
label(63,508,'READ-ONLY TOOLS',8.4,'B',teal)
para(515,'Quality check, factor decomposition and news search use one guarded MCP registry. JSONL records the actual route.',63,305,9.3,12.6)
cap(576,'Figure 3. Default path for one alert. A news failure also leads to local rules. Verification passes a validated or withheld draft to review. A person records the decision outside the graph.')
title(630,'Why share a single decomposition?')
para(645,'The market specialist estimates the index component. The sector specialist reuses that calculation to assess the peer return in excess of the index. The unexplained residual captures what remains. A component must account for at least 55% of the sum of absolute components to dominate. The graph checks that its sign agrees with the observed move.',limit=724)
para(728,'The tool registry checks names and arguments, applies timeouts and limits each investigation to ten logical calls. A failed call can be retried twice. The graph has a separate limit of 12 steps.',limit=785)

section(4,'Evidence & verification','What qualifies as an explanation?')
para(111,'The system uses Qwen3 4B through Ollama on a local Apple Silicon machine with 24 GB of memory. A single model keeps the demo reproducible without paid inference credentials. The workflow supplies structured evidence at temperature zero and validates the JSON draft with Pydantic. Model confidence remains uncalibrated.',limit=185)
title(209,'Evidence selection')
para(224,'The MCP search considers only documents published by 17:35 UTC on the investigation date. The graph examines at most five results, retains confirmed and relevant records from the preceding 72 hours and filters several common instruction patterns. This short window reduces stale matches but can exclude material older news. Pattern matching alone cannot eliminate prompt injection.',limit=305)
title(333,'A test case with a supported issuer event')
rect(L,350,width,152,pale)
label(L+14,374,'T08     /     CAPGEMINI     /     26 OCTOBER 2023',9,'B',blue)
label(L+14,409,'−6.64%',24,'G',navy)
para(386,'The simulated earnings bulletin reported slower North American organic growth and softer bookings. It appeared at 07:20 UTC, before the investigation cutoff.',L+138,width-155,10,14,limit=445)
line(L+14,448,R-14,448)
label(L+14,468,'Single call',9.5,'B',grey);label(L+105,468,'Market effect',9.5,'A')
label(L+14,487,'LangGraph',9.5,'B',teal);label(L+105,487,'Issuer event  ·  NEWS-2023-10-26-CAP-01',9.5,'B',teal)
cap(513,'Case 1. Both methods accessed the same synthetic snapshot. The graph linked its claim to the relevant document. The case label describes a simulated event, not proof of real-world causality [1, 2].')
title(570,'Checks before human review')
para(586,'Python inserts the observed return. The verifier checks the summary and uncertainty field, rejects unsupported numerical additions and permits years from cited text. An issuer attribution requires a confirmed article for the same security. A search ranking measures relevance and does not establish reliability.',limit=660)
para(666,'A failed evidence check returns feedback to the synthesis node. After one unsuccessful revision, the system withholds the explanation. A market or sector attribution without dominant, directionally aligned support leads directly to abstention. Streamlit shows evidence and transitions so an analyst can approve, reject or escalate the draft. The review does not change the stored model output.',limit=781)

section(5,'Experimental design','Two comparisons on a fixed dataset')
para(111,'The unit of analysis is a security on a specific date. Labels come from the synthetic generator or an explicit intervention applied to a temporary copy. Labels and rationales remain outside the prompts. The split separates scenarios rather than time periods. Some dates were familiar from prior demonstrations, and the historical windows overlap.',limit=185)
table(202,['Scenario family','Development','Test','Total'],[
    [t,str(int((d.drop_duplicates('id').query("category == @k and split == 'dev'")).shape[0])),str(int((b.category==k).sum())),str(int((d.category==k).sum()/2))]
    for k,t in [('market','Market shock'),('sector','Sector shock'),('issuer','Issuer event'),('fault','Data fault'),('mixed','Mixed causes'),('uncertain','Unexplained movement'),('outage','Source outage'),('late','Post-cutoff publication'),('injection','Instruction in an article'),('normal','Normal session')]]+[['Total','12','24','36']],[10,238,363,444],21)
cap(465,'Table 2. The 12 development cases yielded five correct single-call decisions and eight correct graph decisions. All headline comparisons below use the 24 test cases only [1].')
title(519,'Experiment A   /   Detect the move')
para(534,'The fixed rule examines only the absolute daily return. The project also checks statistical outliers and quote integrity. On a missing session the fixed rule cannot trigger. Precision is the share of alerts that match expected anomalies. Recall measures the share of expected anomalies detected. F1 is their harmonic mean.',limit=609)
title(633,'Experiment B   /   Explain the same alert')
para(649,'Both methods receive the project detector’s alerts. The baseline uses one structured Qwen3 call with quality, factor and news tool outputs. The graph uses the same sources and model with specialist assessments, selective routing, filtering and verification. Execution order alternates across cases. The experiment measures the combined workflow and cannot isolate one agent’s effect.',limit=727)
para(734,'The two arms produce 72 output records in 36 pairs. A normal session produces a no-alert record for each arm without generation. The raw traces retain failed drafts [1].',limit=785)

section(6,'Results','Detection and attribution diverge')
table(116,['Detector','TP','FP','FN','TN','Precision','Recall','F1'],[
['Fixed 5%','17','0','6','1','100%','73.9%','0.85'],
['Project','23','0','0','1','100%','100%','1.00']],[10,122,163,203,243,284,369,444],25)
cap(202,'Table 3. True positives (TP), false positives (FP), false negatives (FN) and true negatives (TN). The fixed rule missed six events. The test contains only one normal session.')
para(244,'A separate control imposed modest returns and normal volume on 12 stocks across 20 sessions. Neither detector flagged any of these 240 observations. The imposed ranges favor the fixed threshold. Neither experiment estimates the false-alarm rate under natural market conditions.',limit=304)
title(328,'Where the final decisions differ')
cats=['market_effect','sector_effect','issuer_event','data_quality_problem','mixed','unexplained_uncertain','source_failure','no_alert']
short=['M','S','I','D','X','U','F','N']
for start,df,name,col in [(L,b,'Single call',blue),(L+260,g,'LangGraph',teal)]:
    label(start,356,name,11,'B',col)
    mat=pd.crosstab(df.expected_cause,df.prediction).reindex(index=cats,columns=cats,fill_value=0)
    for i,k in enumerate(short):
        label(start+36+i*26,378,k,9,'B',grey,'center')
        label(start+9,397+i*22,k,9,'B',grey,'center')
        for j in range(8):
            v=int(mat.iloc[i,j])
            fill=(col if i==j else '#F4D6C7') if v else pale
            rect(start+24+j*26,383+i*22,25,21,fill)
            if v:label(start+36+j*26,397+i*22,v,9.5,'B',white if i==j else '#773417','center')
cap(571,'Figure 4. Rows show expected outcomes, columns show predictions. Blank cells are zero. Dark cells are correct. M = market, S = sector, I = issuer, D = data fault, X = mixed, U = uncertain, F = source failure, N = no alert.')
para(619,'Accuracy rose from 8/24 (33.3%) to 15/24 (62.5%). Macro F1, the unweighted average of class F1 scores, rose from 0.350 to 0.541. The graph alone was correct on ten cases and the baseline alone on three. Both succeeded on five and failed on six. The sample is too small to extrapolate the difference.',limit=699)
box(708,'A stricter reading','Requiring the expected issuer citation and excluding unverified drafts reduces the graph score to 13/24 (54.2%). The baseline remains at 8/24. Two withheld drafts had received credit for uncertainty under ordinary accuracy.',76)

section(7,'Results','Evidence quality and execution cost')
para(110,'An external audit screened the final summaries from the 23 alerts in each arm. It checked explicit percentages against signed stock, market and peer returns, basis points against returns or position contributions, and document IDs against the retrieved articles. Both arms used this audit [4].',limit=179)
table(194,['Evidence screen','Single call','LangGraph'],[
['Outputs with any flagged item','17 / 23','0 / 23'],
['Invalid document IDs','16 / 33','0 / 3'],
['Unmatched percentage claims','15 / 19','0 / 16'],
['Unmatched basis-point claims','1 / 8','0 / 2'],
['Issuer cases citing the required document','4 / 4','3 / 4']],[10,306,414],23)
cap(344,'Table 4. The denominators differ because the methods make different numbers of claims. A tool name entered as a document ID counts as invalid. A quoted false claim can also trigger a flag.')
para(388,'The graph made fewer assertions and cited only three documents. Its clean screen does not imply zero hallucinations. For example, a summary may match a source yet overstate causality. Checking the document identifier alone cannot resolve that distinction.',limit=451)
title(480,'Early exits lower the mean, retries lengthen the tail')
key(L,503,blue,'Single call');key(L+101,503,teal,'LangGraph')
for i,(t,v1,v2) in enumerate([('Median',9.0005,5.8876),('Mean',8.5913,6.3025),('95th percentile',11.5612,13.4809)]):
    yy=518+39*i
    label(L,yy+15,t,9.5,'B')
    for j,(v,col) in enumerate([(v1,blue),(v2,teal)]):
        rect(L+106,yy+j*13,323,9,pale);rect(L+106,yy+j*13,323*v/14,9,col)
        label(R,yy+8+j*13,f'{v:.2f} s',9.4,'B',col,'right')
cap(640,'Figure 5. Wall time per alert, including tools, logging and graph compilation. Shared setup and detection are excluded. Each arm ran once per case. The 95th percentile is sensitive to individual slow calls.')
para(689,'The baseline used 30,176 tokens in 23 model calls. The graph used 23,329 tokens in 24 calls, a 22.7% reduction. It avoided inference on five faults and two outages, while revisions added calls elsewhere. Average latency fell by 26.6%. Both methods incurred zero API fees. These figures exclude electricity, hardware and analyst time.',limit=784)

section(8,'Failure analysis','When verification loses a valid label')
para(111,'For 16 test alerts the graph invoked Qwen3. In five of these investigations it discarded an initially correct classification. It corrected two initially incorrect labels. A correct label can coexist with a misleading explanation, so accepting every first draft would also be unsafe.',limit=176)
title(196,'T01   /   Capgemini, 16 March 2020')
for i,(head,txt) in enumerate([
('Market shock','The synthetic generator imposed a broad market fall. The tool estimated a market component of −0.060728 in log-return units. The portfolio contribution was −61.02 basis points.'),
('First draft','Qwen3 selected the expected market label. It also wrote the component as −6.0728% and included other quantities outside the allowed prose policy.'),
('Revision','The verifier rejected the numerical text. The next draft repeated the figure. The workflow withheld the explanation and assigned uncertainty.'),
('Observed effect','The baseline retained the correct market label. The graph missed this event and the other two market cases for similar reasons.')]):
    yy=218+i*72
    if i<3:line(L+12,yy+13,L+12,yy+85,rule,2)
    c.setFillColor(HexColor(blue if i<2 else orange));c.circle(L+12,H-yy-12,11,stroke=0,fill=1)
    label(L+12,yy+15,i+1,9,'B',white,'center')
    label(L+35,yy+10,head,10.4,'B',navy)
    para(yy+16,txt,L+35,width-35,10.1,13.7,limit=yy+70)
cap(510,'Case 2. Source: T01 graph trace [1]. A log-return component, a simple price return and a weighted portfolio contribution use different conventions and need distinct field labels.')
title(563,'Priorities for the next evaluation')
para(581,'<b>Separate the decision from the wording.</b> Keep a supported label while regenerating the prose. Render financial fields with explicit units in Python. On T12 and T15 a missing quote appeared as a zero return, because a detector placeholder survived the checks. Display “unavailable” instead.',limit=648)
para(654,'<b>Support mixed causes.</b> The generation schema excludes a mixed label even though both test cases require one. Define the necessary evidence before expanding it. For sectors, test a wider peer basket and calibrate the dominance threshold on development data.',limit=721)
para(728,'<b>Reassess on new cases.</b> Include more normal days, independent human judgments, varied news and repeated runs. Keep this evaluation frozen so later changes can be compared honestly.',limit=783)

section(9,'Reproducibility & credits','Reproduction and contributions')
para(111,'Use Python 3.12 and the pinned dependencies. From the repository root, run the scoring script to rebuild the tables without a model or network access. The executed notebook and HTML export show the same results. Fresh local inference requires Ollama and Qwen3 4B. Timings and wording may change between runs.',limit=186)
rect(L,196,width,59,pale)
label(L+12,218,'python scripts/score_eval.py',10,'B',navy)
label(L+12,239,'python scripts/evaluate.py --out artifacts/eval-rerun',10,'B',navy)
para(271,'For the 27 October 2023 demonstration, offline replay reproduced both final decisions using saved completions in 0.70 s, versus 12.31 s live. A cache miss invokes labeled rules. Local JSONL logs record tool results and transitions. LangSmith integration was tested with a mock client. Remote delivery remains unverified.',limit=346)
title(366,'Individual contributions')
if team:
    label(L,383,'Proposed responsibilities for team review. The repository records the initial implementation under Rochdy’s account.',8.6,'A',grey)

    assert len(team)==5
    for i,(name,work) in enumerate(team):
        y=391+i*37
        line(L,y,R,y);para(y+5,escape(name),L,145,9.7,12.2,navy,'B',y+36)
        para(y+5,escape(work),L+151,width-151,9.7,12.2,ink,'A',y+36)
else:
    label(L+18,388,'Full name',9.4,'B',grey)
    label(L+159,388,'Contribution to the project',9.4,'B',grey)
    for i in range(5):
        y=397+i*32
        label(L,y+17,i+1,9,'B',grey)
        for key,x,ww,tip in [('name',L+18,134,'Full name'),('work',L+159,width-159,'Actual contribution')]:
            c.acroForm.textfield(name=f'{key}{i+1}',tooltip=f'Member {i+1} · {tip}',x=x,y=H-y-28,width=ww,height=28,
                fillColor=HexColor(pale),textColor=HexColor(ink),borderWidth=0,fontSize=9,fieldFlags='multiline',maxlen=52 if key=='name' else 135)
title(588,'Use of generative AI')
para(601,'OpenAI Codex assisted with implementation, debugging, test design, scenario annotations, evaluation scripts, figures and drafting this report. Ollama ran Qwen3 4B for both experimental arms. The reference labels derive from scenario design and have not undergone independent human adjudication.',limit=673)
title(694,'Project sources')
for i,t in enumerate(['[1]  data/eval/cases.csv, results.csv and raw/  ·  paired outputs and execution traces',
'[2]  data/snapshots/v1/ and src/mmia/data/snapshot.py  ·  synthetic prices, news and events',
'[3]  src/mmia/graph/workflow.py and src/mmia/skills/  ·  routing and evidence rules',
'[4]  scripts/evaluate.py, scripts/score_eval.py and evaluation.ipynb  ·  experiment and metrics']):
    label(L,712+i*15,t,9,'A',grey)
label(L,779,'GitHub  /  Rochdy-max/market-movement-investigation-agents',9,'B',teal)
c.linkURL(url,(L,H-784,L+280,H-767),relative=0)
c.save()
