"""
Test script for MCP Server functionality.
Tests product management, customer verification, and order operations
without the Gradio UI layer.
"""

import asyncio
import logging
from agents.mcp import MCPServerStreamableHttp
from agents import Agent, Runner
from agents.extensions.models.litellm_model import LitellmModel
import os
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment
load_dotenv()
MODEL = os.getenv('MODEL', 'openai/gpt-4.1-mini')

# Test credentials from test_cases.md
TEST_CREDENTIALS = [
    {"email": "donaldgarcia@example.net", "pin": "7912"},
    {"email": "michellejames@example.com", "pin": "1520"},
    {"email": "laurahenderson@example.org", "pin": "1488"},
]

class TestResults:
    """Track test results"""
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.tests = []
    
    def add_result(self, test_name: str, passed: bool, message: str = ""):
        self.tests.append({
            "name": test_name,
            "passed": passed,
            "message": message
        })
        if passed:
            self.passed += 1
        else:
            self.failed += 1
    
    def print_summary(self):
        print("\n" + "="*80)
        print("TEST SUMMARY")
        print("="*80)
        for test in self.tests:
            status = "✓ PASS" if test["passed"] else "✗ FAIL"
            print(f"{status}: {test['name']}")
            if test["message"]:
                print(f"  → {test['message']}")
        print("="*80)
        print(f"Total: {self.passed} passed, {self.failed} failed")
        print("="*80)


async def test_mcp_tools():
    """Run comprehensive tests on MCP server tools"""
    results = TestResults()
    
    print("\n" + "="*80)
    print("STARTING MCP SERVER TESTS")
    print("="*80 + "\n")
    
    try:
        # Connect to MCP server
        logger.info("Connecting to MCP server...")
        async with MCPServerStreamableHttp(
            name="Test MCP Server",
            params={
                "url": "https://vipfapwm3x.us-east-1.awsapprunner.com/mcp",
                "timeout": 15,
            },
            cache_tools_list=True,
            max_retry_attempts=3,
        ) as server:
            logger.info("✓ MCP server connection established")
            
            # Create agent with MCP tools
            agent = Agent(
                name="TestAgent",
                instructions="You are a test agent. Use the available MCP tools to fulfill requests precisely and concisely.",
                mcp_servers=[server],
                model=LitellmModel(model=MODEL),
            )
            logger.info(f"✓ Agent created with model: {MODEL}\n")
            
            # ============================================================
            # TEST 1: List Products
            # ============================================================
            print("\n" + "-"*80)
            print("TEST 1: List Products")
            print("-"*80)
            try:
                result = await Runner.run(
                    agent,
                    "List all available products. Show me their names and SKUs."
                )
                response = result.final_output
                print(f"Response: {response}\n")
                
                # Check if response contains product information
                has_products = any(keyword in response.lower() for keyword in ['sku', 'product', 'com-', 'mon-'])
                results.add_result(
                    "List Products",
                    has_products,
                    "Found product listings" if has_products else "No products found in response"
                )
            except Exception as e:
                logger.error(f"Test 1 failed: {e}")
                results.add_result("List Products", False, str(e))
            
            # ============================================================
            # TEST 2: Search Products
            # ============================================================
            print("\n" + "-"*80)
            print("TEST 2: Search Products")
            print("-"*80)
            try:
                result = await Runner.run(
                    agent,
                    "Search for products with 'laptop' in the name or description."
                )
                response = result.final_output
                print(f"Response: {response}\n")
                
                has_search_results = 'laptop' in response.lower() or 'found' in response.lower()
                results.add_result(
                    "Search Products",
                    has_search_results,
                    "Search returned results" if has_search_results else "No search results"
                )
            except Exception as e:
                logger.error(f"Test 2 failed: {e}")
                results.add_result("Search Products", False, str(e))
            
            # ============================================================
            # TEST 3: Get Product by SKU
            # ============================================================
            print("\n" + "-"*80)
            print("TEST 3: Get Product by SKU")
            print("-"*80)
            try:
                result = await Runner.run(
                    agent,
                    "Get detailed information for product SKU 'COM-0001'. Show me the price, stock level, and specifications."
                )
                response = result.final_output
                print(f"Response: {response}\n")
                
                has_details = any(keyword in response.lower() for keyword in ['price', 'stock', 'com-0001'])
                results.add_result(
                    "Get Product by SKU",
                    has_details,
                    "Retrieved product details" if has_details else "Missing product details"
                )
            except Exception as e:
                logger.error(f"Test 3 failed: {e}")
                results.add_result("Get Product by SKU", False, str(e))
            
            # ============================================================
            # TEST 4: Verify Customer (Valid Credentials)
            # ============================================================
            print("\n" + "-"*80)
            print("TEST 4: Verify Customer with Valid Credentials")
            print("-"*80)
            creds = TEST_CREDENTIALS[0]
            try:
                result = await Runner.run(
                    agent,
                    f"Verify customer with email '{creds['email']}' and PIN '{creds['pin']}'. Tell me if verification succeeded and show customer details."
                )
                response = result.final_output
                print(f"Response: {response}\n")
                
                verified = any(keyword in response.lower() for keyword in ['verified', 'success', 'correct', 'valid'])
                results.add_result(
                    "Verify Customer (Valid)",
                    verified,
                    "Customer verified successfully" if verified else "Verification failed"
                )
            except Exception as e:
                logger.error(f"Test 4 failed: {e}")
                results.add_result("Verify Customer (Valid)", False, str(e))
            
            # ============================================================
            # TEST 5: Verify Customer (Invalid PIN)
            # ============================================================
            print("\n" + "-"*80)
            print("TEST 5: Verify Customer with Invalid PIN")
            print("-"*80)
            try:
                result = await Runner.run(
                    agent,
                    f"Try to verify customer with email '{creds['email']}' and PIN '0000'. Tell me if it failed."
                )
                response = result.final_output
                print(f"Response: {response}\n")
                
                failed_properly = any(keyword in response.lower() for keyword in ['incorrect', 'failed', 'invalid', 'not found', 'wrong'])
                results.add_result(
                    "Verify Customer (Invalid PIN)",
                    failed_properly,
                    "Invalid PIN rejected correctly" if failed_properly else "Should have failed verification"
                )
            except Exception as e:
                logger.error(f"Test 5 failed: {e}")
                results.add_result("Verify Customer (Invalid PIN)", False, str(e))
            
            # ============================================================
            # TEST 6: List Orders
            # ============================================================
            print("\n" + "-"*80)
            print("TEST 6: List Orders for Customer")
            print("-"*80)
            try:
                result = await Runner.run(
                    agent,
                    f"First verify the customer with email '{creds['email']}' and PIN '{creds['pin']}', then list all their orders. Show order IDs and statuses."
                )
                response = result.final_output
                print(f"Response: {response}\n")
                
                has_orders = any(keyword in response.lower() for keyword in ['order', 'ord-', 'status', 'submitted', 'fulfilled'])
                results.add_result(
                    "List Orders",
                    has_orders,
                    "Retrieved order list" if has_orders else "No orders found"
                )
            except Exception as e:
                logger.error(f"Test 6 failed: {e}")
                results.add_result("List Orders", False, str(e))
            
            # ============================================================
            # TEST 7: Get Order Details
            # ============================================================
            print("\n" + "-"*80)
            print("TEST 7: Get Order Details")
            print("-"*80)
            try:
                result = await Runner.run(
                    agent,
                    "Get detailed information for any recent order. Show me the items, quantities, and total price."
                )
                response = result.final_output
                print(f"Response: {response}\n")
                
                has_order_details = any(keyword in response.lower() for keyword in ['item', 'quantity', 'total', 'price', 'sku'])
                results.add_result(
                    "Get Order Details",
                    has_order_details,
                    "Retrieved order details" if has_order_details else "Missing order details"
                )
            except Exception as e:
                logger.error(f"Test 7 failed: {e}")
                results.add_result("Get Order Details", False, str(e))
            
            # ============================================================
            # TEST 8: Create Order
            # ============================================================
            print("\n" + "-"*80)
            print("TEST 8: Create New Order")
            print("-"*80)
            try:
                result = await Runner.run(
                    agent,
                    f"""First verify customer '{creds['email']}' with PIN '{creds['pin']}', 
                    then create a new order with 1 unit of SKU 'COM-0001'. 
                    Show me the order confirmation with the order ID."""
                )
                response = result.final_output
                print(f"Response: {response}\n")
                
                order_created = any(keyword in response.lower() for keyword in ['order', 'created', 'ord-', 'submitted', 'confirmation', 'success'])
                results.add_result(
                    "Create Order",
                    order_created,
                    "Order created successfully" if order_created else "Order creation failed"
                )
            except Exception as e:
                logger.error(f"Test 8 failed: {e}")
                results.add_result("Create Order", False, str(e))
            
            # ============================================================
            # TEST 9: Complete Conversation Flow
            # ============================================================
            print("\n" + "-"*80)
            print("TEST 9: Complete Conversation Flow")
            print("-"*80)
            try:
                # Multi-turn conversation
                print("Turn 1: Initial greeting and product inquiry")
                result1 = await Runner.run(
                    agent,
                    "Hello! I'm looking for a good laptop for work. Can you show me what you have?"
                )
                print(f"Response: {result1.final_output}\n")
                
                print("Turn 2: Get specific product details")
                result2 = await Runner.run(
                    agent,
                    "Tell me more about the first laptop you mentioned. What's the price and specs?"
                )
                print(f"Response: {result2.final_output}\n")
                
                print("Turn 3: Verify identity")
                result3 = await Runner.run(
                    agent,
                    f"I'd like to place an order. My email is {creds['email']} and PIN is {creds['pin']}."
                )
                print(f"Response: {result3.final_output}\n")
                
                print("Turn 4: Place order")
                result4 = await Runner.run(
                    agent,
                    "Great! Please create an order for 1 unit of that laptop."
                )
                print(f"Response: {result4.final_output}\n")
                
                # Check if conversation flow worked
                conversation_success = (
                    'laptop' in result1.final_output.lower() and
                    ('price' in result2.final_output.lower() or 'spec' in result2.final_output.lower()) and
                    ('verified' in result3.final_output.lower() or 'success' in result3.final_output.lower()) and
                    ('order' in result4.final_output.lower() or 'created' in result4.final_output.lower())
                )
                
                results.add_result(
                    "Complete Conversation Flow",
                    conversation_success,
                    "Multi-turn conversation succeeded" if conversation_success else "Conversation flow incomplete"
                )
            except Exception as e:
                logger.error(f"Test 9 failed: {e}")
                results.add_result("Complete Conversation Flow", False, str(e))
            
            # ============================================================
            # TEST 10: Error Handling - Non-existent Product
            # ============================================================
            print("\n" + "-"*80)
            print("TEST 10: Error Handling - Non-existent Product")
            print("-"*80)
            try:
                result = await Runner.run(
                    agent,
                    "Get product details for SKU 'INVALID-9999'."
                )
                response = result.final_output
                print(f"Response: {response}\n")
                
                error_handled = any(keyword in response.lower() for keyword in ['not found', 'does not exist', 'invalid', 'error', 'cannot find'])
                results.add_result(
                    "Error Handling (Invalid SKU)",
                    error_handled,
                    "Error handled gracefully" if error_handled else "Should have returned error"
                )
            except Exception as e:
                logger.error(f"Test 10 failed: {e}")
                results.add_result("Error Handling (Invalid SKU)", False, str(e))
            
    except Exception as e:
        logger.error(f"Fatal error in test suite: {e}", exc_info=True)
        results.add_result("MCP Server Connection", False, str(e))
    
    # Print results summary
    results.print_summary()
    
    return results.failed == 0


async def main():
    """Main test runner"""
    print("\n" + "="*80)
    print("MCP SERVER FUNCTIONALITY TEST SUITE")
    print("Testing product management, customer verification, and order operations")
    print("="*80)
    
    success = await test_mcp_tools()
    
    if success:
        print("\n✓ All tests passed!")
        return 0
    else:
        print("\n✗ Some tests failed. See summary above.")
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    exit(exit_code)
