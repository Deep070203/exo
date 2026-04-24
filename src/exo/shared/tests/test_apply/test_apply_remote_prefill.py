from exo.shared.apply import apply_remote_prefill_ready
from exo.shared.types.events import RemotePrefillReady
from exo.shared.types.state import State
from exo.shared.types.tasks import TaskId


def test_apply_remote_prefill_ready_adds_endpoint() -> None:
    task_id = TaskId()
    state = State()

    new_state = apply_remote_prefill_ready(
        RemotePrefillReady(
            task_id=task_id,
            endpoint="10.0.0.1:55123",
            request_id="req-1",
            num_tokens=4096,
        ),
        state,
    )

    assert task_id in new_state.remote_prefill_endpoints
    ep = new_state.remote_prefill_endpoints[task_id]
    assert ep.endpoint == "10.0.0.1:55123"
    assert ep.request_id == "req-1"
    assert ep.num_tokens == 4096


def test_apply_remote_prefill_ready_overwrites_existing_endpoint() -> None:
    task_id = TaskId()
    state = State()

    s1 = apply_remote_prefill_ready(
        RemotePrefillReady(
            task_id=task_id, endpoint="a:1", request_id="r1", num_tokens=10
        ),
        state,
    )
    s2 = apply_remote_prefill_ready(
        RemotePrefillReady(
            task_id=task_id, endpoint="b:2", request_id="r2", num_tokens=20
        ),
        s1,
    )

    assert len(s2.remote_prefill_endpoints) == 1
    ep = s2.remote_prefill_endpoints[task_id]
    assert ep.endpoint == "b:2"
    assert ep.request_id == "r2"
    assert ep.num_tokens == 20


def test_apply_preserves_other_endpoints() -> None:
    a = TaskId()
    b = TaskId()
    state = State()

    s1 = apply_remote_prefill_ready(
        RemotePrefillReady(task_id=a, endpoint="a:1", request_id="ra", num_tokens=1),
        state,
    )
    s2 = apply_remote_prefill_ready(
        RemotePrefillReady(task_id=b, endpoint="b:2", request_id="rb", num_tokens=2),
        s1,
    )

    assert set(s2.remote_prefill_endpoints.keys()) == {a, b}
    assert s2.remote_prefill_endpoints[a].endpoint == "a:1"
    assert s2.remote_prefill_endpoints[b].endpoint == "b:2"
