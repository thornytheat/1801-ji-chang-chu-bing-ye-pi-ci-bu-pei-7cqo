import csv
from io import StringIO
import numpy as np
from fastapi.testclient import TestClient
from glycol_watch.api import app
from glycol_watch.profile import deice_BASE_CAPACITY
from glycol_watch.workflow import Session,deice_DEFAULT_INPUT


def _sample_rows():
    deice_reader=csv.DictReader(StringIO(deice_DEFAULT_INPUT.read_text(encoding='utf-8-sig')))
    return deice_reader.fieldnames,list(deice_reader)


def _cloned_source(tmp_path,rows):
    deice_header,_=_sample_rows()
    deice_buffer=StringIO()
    deice_writer=csv.DictWriter(deice_buffer,fieldnames=deice_header,lineterminator='\n')
    deice_writer.writeheader()
    deice_writer.writerows(rows)
    deice_destination=tmp_path/'source.csv'
    deice_destination.write_text(deice_buffer.getvalue(),encoding='utf-8')
    return deice_destination


def test_api_runs_full_business_document(monkeypatch,tmp_path):
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    deice_client=TestClient(app)
    assert deice_client.get('/health').json()['status']=='ok'
    before=deice_client.get('/api/plan').json()['report']
    assert before['summary']['used']>0
    assert before['evidence']['validation']['count']>25
    deice_response=deice_client.post('/api/preview',json={'capacity':0})
    assert deice_response.status_code==200
    after=deice_response.json()['report']
    assert after['summary']['used']==0
    assert deice_response.json()['comparison']['changed']
    deice_first=before['queue'][0]['reference']
    assert deice_client.get('/api/records/'+deice_first).json()['reference']==deice_first
    assert deice_client.get('/api/records/not-found').status_code==404
    deice_rejected=deice_client.get('/api/rejections').json()['rows']
    assert len(deice_rejected)==before['evidence']['source']['rejected']
    deice_csv_result=deice_client.get('/api/export?capacity=0')
    rows=list(csv.DictReader(StringIO(deice_csv_result.content.decode('utf-8-sig'))))
    assert len(rows)==after['summary']['total'] and sum(int(row['units']) for row in rows)==0
    payload={'capacity':0,'unavailable':[],'fingerprint':after['fingerprint'],'operator':'验收复核员',
             'key':'check-end-to-end','expected_revision':0}
    deice_issue=deice_client.post('/api/issue',json=payload)
    assert deice_issue.status_code==201 and deice_issue.json()['revision']==1
    assert deice_client.post('/api/issue',json=payload).status_code==200
    assert deice_client.post('/api/issue',json={**payload,'capacity':deice_BASE_CAPACITY}).status_code==409
    assert deice_client.get('/api/issued/1').json()==deice_issue.json()


def test_diagnostics_and_records_cite_same_training_window(monkeypatch,tmp_path):
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    deice_client=TestClient(app)
    reference=deice_client.get('/api/plan').json()['report']['queue'][0]['reference']
    deice_detail=deice_client.get('/api/records/'+reference).json()
    assert {row['field'] for row in deice_detail['measurement_bounds']}=={row['field'] for row in deice_detail['signals']}
    deice_horizon=deice_client.get('/api/diagnostics').json()
    assert sum(row['observed'] for row in deice_horizon['residuals']['bands'])>25
    assert len(deice_horizon['area_impact'])==3
    assert deice_horizon['capacity_sensitivity'][0]['capacity']==0
    assert deice_horizon['timeline']['queued']==deice_horizon['outlier_reasons']['items']


def test_session_adoption_paths(session):
    assert session.adoption['reason']=='NO_INCUMBENT'
    assert session.model is session.candidate
    deice_same=Session(incumbent=session.candidate)
    assert deice_same.adoption['adopt'] and deice_same.model is deice_same.candidate
    from glycol_watch.refill_fit.contracts import deice_Fitted
    deice_oracle=deice_Fitted('ridge',lambda matrix: np.full(len(matrix),1e6),{},8,False,0)
    deice_held=Session(incumbent=deice_oracle)
    assert deice_held.adoption['reason']=='HELD_BACK' and deice_held.model is deice_oracle
    assert '北远机坪' in deice_held.adoption['held']


def test_weight_update_forces_recalculation_and_keeps_receipts(monkeypatch,tmp_path):
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    deice_client=TestClient(app)
    deice_report=deice_client.get('/api/plan').json()['report']
    deice_payload={'capacity':deice_report['scenario']['capacity'],'unavailable':[],
                   'fingerprint':deice_report['fingerprint'],'operator':'验收复核员',
                   'key':'weights-v1','expected_revision':0}
    assert deice_client.post('/api/issue',json=deice_payload).status_code==201
    deice_altered=_cloned_source(tmp_path,[{**row,'outcome':'9.16306'} if row['reference']=='GLY-00001' else row
                                           for row in _sample_rows()[1]])
    monkeypatch.setenv('BATCH_SOURCE',str(deice_altered))
    deice_moved=deice_client.get('/api/plan').json()['report']
    assert deice_moved['fingerprint']!=deice_report['fingerprint']
    deice_stale=deice_client.post('/api/issue',json={**deice_payload,'expected_revision':1})
    assert deice_stale.status_code==409
    deice_signed=deice_client.get('/api/issued/1').json()
    assert deice_signed['report']==deice_report
    assert deice_signed['report']['fingerprint']==deice_report['fingerprint']


def test_regional_underestimate_holds_back_signed_model(monkeypatch,tmp_path):
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    deice_client=TestClient(app)
    deice_plan=deice_client.get('/api/plan').json()
    assert deice_plan['adoption']['reason']=='NO_INCUMBENT'
    deice_report=deice_plan['report']
    deice_payload={'capacity':deice_report['scenario']['capacity'],'unavailable':[],
                   'fingerprint':deice_report['fingerprint'],'operator':'验收复核员',
                   'key':'baseline-weights','expected_revision':0}
    assert deice_client.post('/api/issue',json=deice_payload).status_code==201
    _,deice_rows=_sample_rows()
    deice_north=[row for row in deice_rows if row['area']=='北远机坪' and row['happened']<'2025-11-20' and row['outcome']]
    deice_extra=[{**row,'reference':f'GLY-9{index:04d}','outcome':f"{float(row['outcome'])*0.5:.5f}"}
                 for index,row in enumerate(deice_north[:2])]
    monkeypatch.setenv('BATCH_SOURCE',str(_cloned_source(tmp_path,deice_rows+deice_extra)))
    deice_follow=deice_client.get('/api/plan').json()
    assert deice_follow['adoption']['reason']=='HELD_BACK'
    assert '北远机坪' in deice_follow['adoption']['held']
    deice_verdicts={row['area']:row['verdict'] for row in deice_follow['adoption']['areas']}
    assert deice_verdicts['北远机坪']=='WORSENING'
    assert deice_follow['report']['evidence']['model']==deice_report['evidence']['model']
    assert deice_client.get('/api/diagnostics').json()['adoption']['reason']=='HELD_BACK'
    assert deice_client.get('/api/issued/1').json()['report']==deice_report
