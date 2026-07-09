from pydantic import BaseModel, EmailStr
from typing import Literal
from datetime import datetime

class Contract:
    id: str
    status: Literal["planned", "approved", "executing", "completed", "failed"]
    
    # 실행 전 UI
    steps: list[ContractStep]
    estimated_cost: float
    requires_approval: bool
    
    # 실행 후 로그
    actual_cost: float | None
    execution_log: list[StepLog]
    compensation_triggered: bool
    executed_at: datetime | None

class Skill:
    id: str
    name: str                  # 사용자가 직접 붙인 이름
    derived_from: str          # contract_id
    created_by_user: bool = True  # 항상 True
    intent_description: str    # 사용자가 직접 작성하거나 LLM이 초안 제안
    capability_sequence: list[str]
    actual_cost: float         # 이 실행에서 나온 실제 비용
    parameterizable: list[str] # 다음에 바꿀 수 있는 파라미터
    usage_count: int = 0
    success_rate: float = 1.0  # 이후 재사용 결과로 갱신