import os
import asyncio
from pydantic import BaseModel
from connection import config
from agents import Agent, Runner, RunContextWrapper, function_tool, trace
from dotenv import load_dotenv

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# 1. BANK ACCOUNT CONTEXT
class BankAccount(BaseModel):
    account_number: int | str
    customer_name: str
    account_balance: int | float
    account_type: str

bank_account = BankAccount(
    account_number="ACC-789456",
    customer_name="Fatima Khan",
    account_balance=75500.50,
    account_type="savings"
)

# 2. STUDENT PROFILE CONTEXT
class StudentProfile(BaseModel):
    student_id: str | int
    student_name: str
    current_semester: str | int
    total_courses: int

student_profile = StudentProfile(
    student_id="STU-456",
    student_name="Hassan Ahmed",
    current_semester=4,
    total_courses=5
)

# 3. LIBRARY BOOK CONTEXT
class LibraryBook(BaseModel):
    book_id: str | int
    book_title: str
    author_name: str
    is_available: bool

library_book = LibraryBook(
    book_id="BOOK-123",
    book_title="Python Programming",
    author_name="John Smith",
    is_available=True
)

# TOOLS
@function_tool
def get_bank_info(wrapper: RunContextWrapper[BankAccount]):
    return f"Customer Name: {wrapper.context.customer_name}, Account Number: {wrapper.context.account_number}, Balance: {wrapper.context.account_balance}, Type: {wrapper.context.account_type}"

@function_tool
def get_student_info(wrapper: RunContextWrapper[StudentProfile]):
    return f"Student Name: {wrapper.context.student_name}, ID: {wrapper.context.student_id}, Semester: {wrapper.context.current_semester}, Courses: {wrapper.context.total_courses}"

@function_tool
def get_book_info(wrapper: RunContextWrapper[LibraryBook]):
    return f"Book ID: {wrapper.context.book_id}, Title: {wrapper.context.book_title}, Author: {wrapper.context.author_name}, Available: {wrapper.context.is_available}"

# AGENTS
bank_agent = Agent(
    name="Bank_Agent",
    instructions="You are a bank agent. Always call the tool to provide customer bank information.",
    tools=[get_bank_info]
)

student_agent = Agent(
    name="Student_Agent",
    instructions="You are a student agent. Always call the tool to provide student information.",
    tools=[get_student_info]
)

library_agent = Agent(
    name="Library_Agent",
    instructions="You are a library agent. Always call the tool to provide book information.",
    tools=[get_book_info]
)

# SINGLE MAIN FUNCTION
async def main():
    with trace("Bank Account Info"):
        bank_result = await Runner.run(
            bank_agent,
            "Provide customer bank information.",
            run_config=config,
            context=bank_account
        )
        print("Bank Agent:", bank_result.final_output)

    with trace("Student Profile Info"):
        student_result = await Runner.run(
            student_agent,
            "Provide student information.",
            run_config=config,
            context=student_profile
        )
        print("Student Agent:", student_result.final_output)

    with trace("Library Book Info"):
        book_result = await Runner.run(
            library_agent,
            "Provide book information.",
            run_config=config,
            context=library_book
        )
        print("Library Agent:", book_result.final_output)

if __name__ == "__main__":
    asyncio.run(main())
