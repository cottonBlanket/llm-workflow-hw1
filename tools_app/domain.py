"""Три инструмента с общим строгим контрактом и read-only SQLite."""
from __future__ import annotations
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Annotated,Literal
from pydantic import BaseModel,ConfigDict,Field,ValidationError

OrderId=Annotated[str,Field(pattern=r'^ORD-[0-9]{4}$')]
Status=Literal['processing','shipped','delivered']
Topic=Literal['delivery','return','cancellation']
class Args(BaseModel):model_config=ConfigDict(extra='forbid',strict=True)
class OrderArgs(Args):order_id:OrderId
class PolicyArgs(Args):topic:Topic
class ResolutionArgs(Args):
    order_id:OrderId
    request_type:Literal['return','cancel']
    observed_status:Status

MODELS={'get_order':OrderArgs,'get_policy':PolicyArgs,'check_resolution_options':ResolutionArgs}
DESCRIPTIONS={
 'get_order':'Получить факты учебного заказа по номеру: статус, оплату, число дней после доставки. Только чтение.',
 'get_policy':'Прочитать учебные правила магазина по теме delivery, return или cancellation. Только чтение.',
 'check_resolution_options':'Проверить допустимость заявки на возврат/отмену по учебным правилам. Сначала узнай observed_status через get_order. Операция НЕ выполняет отмену или возврат.'}

def tool_definitions():
    return [{'type':'function','function':{'name':name,'description':DESCRIPTIONS[name],
        'parameters':model.model_json_schema()}} for name,model in MODELS.items()]

class ToolError(Exception):
    def __init__(self,code):self.code=code;super().__init__(code)

class Store:
    def __init__(self,db:Path):self.db=db.resolve()
    def connect(self):
        # Ограничение на уровне соединения, а не только обещание не писать SQL.
        con=sqlite3.connect(self.db.as_uri()+'?mode=ro',uri=True)
        con.execute('PRAGMA query_only=ON')
        con.row_factory=sqlite3.Row
        return con
    def get_order(self,order_id:str):
        with closing(self.connect()) as con:
            row=con.execute('SELECT order_id,status,paid,days_since_delivery FROM orders WHERE order_id=?',(order_id,)).fetchone()
        if row is None:raise ToolError('order_not_found')
        data=dict(row);data['paid']=bool(data['paid']);return data
    def get_policy(self,topic:str):
        with closing(self.connect()) as con:
            row=con.execute('SELECT code,topic,text FROM policies WHERE topic=?',(topic,)).fetchone()
        if row is None:raise ToolError('policy_not_found')
        return dict(row)
    def check_resolution_options(self,order_id:str,request_type:str,observed_status:str):
        order=self.get_order(order_id)
        if order['status']!=observed_status:raise ToolError('stale_or_wrong_observed_status')
        topic='return' if request_type=='return' else 'cancellation'
        policy=self.get_policy(topic)
        if request_type=='cancel':
            eligible=order['status']=='processing'
            reason='not_yet_shipped' if eligible else 'already_shipped_or_delivered'
            option='cancel_request'
        else:
            eligible=order['status']=='delivered' and order['paid'] and order['days_since_delivery'] is not None and order['days_since_delivery']<=14
            reason='within_14_day_window' if eligible else 'outside_demo_return_conditions'
            option='return_request'
        return {'order_id':order_id,'eligible':eligible,'reason':reason,'policy_code':policy['code'],
                'allowed_options':[option] if eligible else [],'executed':False}
    def dispatch(self,name:str,arguments:dict):
        if name not in MODELS:return {'ok':False,'error':{'code':'tool_not_allowed'}}
        try:
            args=MODELS[name].model_validate(arguments)
        except ValidationError as exc:
            return {'ok':False,'error':{'code':'invalid_arguments','fields':['.'.join(map(str,e['loc'])) for e in exc.errors()]}}
        try:
            return {'ok':True,'data':getattr(self,name)(**args.model_dump())}
        except ToolError as exc:return {'ok':False,'error':{'code':exc.code}}
        except sqlite3.Error:return {'ok':False,'error':{'code':'database_error'}}


def init_db(db:Path,fixtures:Path):
    """Явная подготовка учебных данных вне LLM. Существующую БД не перезаписывает."""
    if db.exists():raise FileExistsError(db)
    db.parent.mkdir(parents=True,exist_ok=True)
    data=json.loads(fixtures.read_text())
    with closing(sqlite3.connect(db)) as con:
        con.executescript('CREATE TABLE orders(order_id TEXT PRIMARY KEY,status TEXT,paid INTEGER,days_since_delivery INTEGER); CREATE TABLE policies(code TEXT,topic TEXT PRIMARY KEY,text TEXT);')
        con.executemany('INSERT INTO orders VALUES(:order_id,:status,:paid,:days_since_delivery)',data['orders'])
        con.executemany('INSERT INTO policies VALUES(:code,:topic,:text)',data['policies'])
        con.commit()
