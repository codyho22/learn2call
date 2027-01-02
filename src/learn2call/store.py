"""The fake online store: its policy, its tools, and the database they change.

The store comes from tau2-bench. This file is the only place the agent touches it, so the
rest of the code does not need to know how tau2-bench works.
"""
from dataclasses import dataclass
from typing import Any

from tau2.data_model.message import ToolCall
from tau2.domains.retail.environment import get_environment


@dataclass(frozen=True)
class ToolResult:
    """What a tool returned, as the text the model will read."""

    text: str
    failed: bool


class RetailStore:
    """One private copy of the store. Changes stay in memory and never reach the files."""

    def __init__(self) -> None:
        self._env = get_environment()

    @property
    def policy(self) -> str:
        """The rules the agent must follow, in plain English."""
        return self._env.get_policy()

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        """The tools, described in the format that models expect."""
        return [tool.openai_schema for tool in self._env.get_tools()]

    def changes_data(self, tool_name: str) -> bool:
        """Whether a tool can change the database. Raises KeyError for an unknown tool."""
        return self._env.tools.tool_mutates_state(tool_name)

    def run_tool(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run a tool. A refusal comes back as a failed result, so the agent can react to it.

        This does not ask the customer anything. The confirmation step has to come first.
        """
        response = self._env.get_response(ToolCall(name=tool_name, arguments=arguments))
        return ToolResult(text=response.content, failed=response.error)

    def fingerprint(self) -> str:
        """A short code for the whole database. It changes if any data changes."""
        return self._env.get_db_hash()
