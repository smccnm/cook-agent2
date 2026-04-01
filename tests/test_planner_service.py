import asyncio

import pytest

from cook_agent.llm.planner import PlannerService
from cook_agent.models import UserMenuConstraints


class _SlowProvider:
    async def generate_structured(self, **kwargs):
        await asyncio.sleep(0.05)
        return UserMenuConstraints(search_queries=["slow"])


class _BrokenProvider:
    async def generate_structured(self, **kwargs):
        raise ValueError("bad structured output")


@pytest.mark.asyncio
async def test_planner_service_falls_back_to_local_parser_on_timeout():
    service = PlannerService(_SlowProvider(), timeout_seconds=0.01)

    result = await service.plan("我有3个土豆、2个番茄、1块豆腐，2人吃，想做两菜一汤，清淡少油，不吃花生")

    assert result.portion_size == 2
    assert result.global_requests == "两菜一汤"
    assert len(result.search_queries) >= 4
    assert "清淡" in result.flavor_preferences


@pytest.mark.asyncio
async def test_planner_service_falls_back_to_local_parser_on_error():
    service = PlannerService(_BrokenProvider(), timeout_seconds=0.01)

    result = await service.plan("我有2个鸡蛋和1个番茄，1人吃，做一菜一汤")

    assert result.portion_size == 1
    assert result.global_requests
    assert len(result.search_queries) >= 4
