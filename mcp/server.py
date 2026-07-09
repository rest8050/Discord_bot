from fastmcp import FastMCP 

mcp = FastMCP("Demo")

@mcp.tool
def add(a:int, b:int)-> int:
    """
    두 정수를 더합니다.
    """
    return a + b

@mcp.tool
def add2(a:int, b:int):
    return a + b

if __name__ == "__main__":
    mcp.run()