from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain.agents import create_agent
from pydantic import BaseModel, Field
from langsmith import traceable

load_dotenv()


model = "gemini-3.5-flash"


class ABAPCodeResponse(BaseModel):
    """Schema for the ABAP code generation agent response"""

    object_type: str = Field(description="The type of ABAP object generated (e.g. report, class, function_module)")
    code: str = Field(description="The complete generated ABAP source code")
    explanation: str = Field(description="A short explanation of what the code does and how to use it")


@tool
def get_abap_template(object_type: str) -> str:
    """Get a skeleton template for an ABAP object type.
    Available object types: report, class, function_module, cds_view.
    """
    print(f">>Executing get_abap_template with object_type: {object_type}")
    templates = {
        "report": (
            "REPORT z<report_name>.\n\n"
            "* Data declarations\n"
            "DATA: lv_value TYPE string.\n\n"
            "START-OF-SELECTION.\n"
            "  \" Main logic goes here\n"
            "  WRITE: / 'Hello'."
        ),
        "class": (
            "CLASS zcl_<class_name> DEFINITION\n"
            "  PUBLIC\n"
            "  FINAL\n"
            "  CREATE PUBLIC.\n\n"
            "  PUBLIC SECTION.\n"
            "    METHODS: <method_name>\n"
            "      IMPORTING iv_input TYPE string\n"
            "      RETURNING VALUE(rv_result) TYPE string.\n"
            "ENDCLASS.\n\n"
            "CLASS zcl_<class_name> IMPLEMENTATION.\n"
            "  METHOD <method_name>.\n"
            "    \" Method logic goes here\n"
            "  ENDMETHOD.\n"
            "ENDCLASS."
        ),
        "function_module": (
            "FUNCTION z_<function_name>.\n"
            "*\"----------------------------------------------------------------------\n"
            "*\"  IMPORTING\n"
            "*\"     VALUE(IV_INPUT) TYPE STRING\n"
            "*\"  EXPORTING\n"
            "*\"     VALUE(EV_OUTPUT) TYPE STRING\n"
            "*\"----------------------------------------------------------------------\n"
            "  \" Function logic goes here\n"
            "ENDFUNCTION."
        ),
        "cds_view": (
            "@AbapCatalog.viewEnhancementCategory: [#NONE]\n"
            "@AccessControl.authorizationCheck: #NOT_REQUIRED\n"
            "@EndUserText.label: '<description>'\n"
            "define view entity Z_<view_name>\n"
            "  as select from <source_table>\n"
            "{\n"
            "  key <field1>,\n"
            "      <field2>\n"
            "}"
        ),
    }
    return templates.get(
        object_type,
        f"No template found for '{object_type}'. Available: {', '.join(templates.keys())}",
    )


@tool
def get_naming_conventions(object_type: str) -> str:
    """Get SAP naming conventions for a given ABAP object type.
    Available object types: report, class, function_module, cds_view, variable.
    """
    print(f">>Executing get_naming_conventions with object_type: {object_type}")
    conventions = {
        "report": "Custom reports start with Z or Y, e.g. ZR_SALES_REPORT. Max 30 characters.",
        "class": "Custom classes start with ZCL_ or YCL_, e.g. ZCL_INVOICE_PROCESSOR. Interfaces use ZIF_.",
        "function_module": "Custom function modules start with Z_ or Y_, e.g. Z_CALCULATE_TAX.",
        "cds_view": "CDS view entities start with Z or Y, e.g. Z_I_SALESORDER (I = interface view, C = consumption view).",
        "variable": (
            "Prefixes: lv_ (local variable), gv_ (global variable), ls_ (local structure), "
            "lt_ (local internal table), iv_/ev_/cv_ (importing/exporting/changing params), "
            "rv_ (returning param), lo_ (local object reference)."
        ),
    }
    return conventions.get(
        object_type,
        f"No conventions found for '{object_type}'. Available: {', '.join(conventions.keys())}",
    )


@tool
def validate_abap_code(code: str) -> str:
    """Run basic sanity checks on generated ABAP code and return a list of issues found."""
    print(">>Executing validate_abap_code")
    issues = []
    lines = [line.rstrip() for line in code.splitlines() if line.strip()]

    statement_lines = [
        line for line in lines
        if not line.strip().startswith(("*", '"')) and not line.strip().startswith("@")
    ]
    if statement_lines:
        # Very rough check: ABAP statements end with a period
        last_line = statement_lines[-1].strip()
        if not last_line.endswith("."):
            issues.append("Last statement does not end with a period (.)")

    upper_code = code.upper()
    if "CLASS " in upper_code and "ENDCLASS" not in upper_code:
        issues.append("CLASS definition is missing ENDCLASS.")
    if "METHOD " in upper_code and "ENDMETHOD" not in upper_code:
        issues.append("METHOD implementation is missing ENDMETHOD.")
    if "FUNCTION " in upper_code and "ENDFUNCTION" not in upper_code:
        issues.append("FUNCTION is missing ENDFUNCTION.")
    if "LOOP AT" in upper_code and "ENDLOOP" not in upper_code:
        issues.append("LOOP AT is missing ENDLOOP.")
    if "IF " in upper_code and "ENDIF" not in upper_code:
        issues.append("IF statement is missing ENDIF.")

    if not issues:
        return "No issues found. Code passes basic validation."
    return "Issues found:\n- " + "\n- ".join(issues)


SYSTEM_PROMPT = """You are an expert SAP ABAP developer assistant that generates clean,
modern ABAP code following SAP best practices.

When generating code:
1. Use get_abap_template to fetch a skeleton for the requested object type.
2. Use get_naming_conventions to apply correct SAP naming conventions.
3. Fill in the template with the logic the user asked for, preferring modern
   ABAP syntax (inline declarations, string templates, functional method calls).
4. Use validate_abap_code to check your generated code before returning it,
   and fix any issues it reports.
"""


@traceable
def run_agent(query: str):
    """Run the ABAP code generation agent with the given query."""
    llm = ChatGoogleGenerativeAI(model=model, temperature=0)
    tools = [get_abap_template, get_naming_conventions, validate_abap_code]
    agent = create_agent(model=llm, tools=tools, response_format=ABAPCodeResponse)

    agent_response = agent.invoke(
        {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=query),
            ]
        }
    )
    return agent_response


def main():
    print("Starting the ABAP code generation agent...\n")
    response = run_agent(
        "Generate an ABAP report that reads flight data from the SFLIGHT table "
        "and displays carrier ID, connection ID, and price for each flight."
    )
    result = response["structured_response"]
    print(f"Object type: {result.object_type}\n")
    print(result.code)
    print(f"\nExplanation: {result.explanation}")


if __name__ == "__main__":
    main()
