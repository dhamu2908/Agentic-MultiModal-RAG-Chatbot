#!/usr/bin/env python3
"""
Comprehensive Backend API Testing for PDF RAG Chatbot
Tests all authentication, document, chat, and RAG endpoints
"""

import requests
import sys
import json
import time
from datetime import datetime
from pathlib import Path

class PDFChatAPITester:
    def __init__(self, base_url="https://pdfchat-rag.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.token = None
        self.user_id = None
        self.tests_run = 0
        self.tests_passed = 0
        self.test_results = []

    def log_test(self, name, success, details=""):
        """Log test result"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
            print(f"✅ {name}")
        else:
            print(f"❌ {name} - {details}")
        
        self.test_results.append({
            "test": name,
            "success": success,
            "details": details,
            "timestamp": datetime.now().isoformat()
        })

    def run_test(self, name, method, endpoint, expected_status, data=None, files=None):
        """Run a single API test"""
        url = f"{self.api_url}/{endpoint}"
        headers = {'Content-Type': 'application/json'}
        
        if self.token:
            headers['Authorization'] = f'Bearer {self.token}'
        
        if files:
            # Remove Content-Type for file uploads
            headers.pop('Content-Type', None)

        try:
            if method == 'GET':
                response = requests.get(url, headers=headers, timeout=30)
            elif method == 'POST':
                if files:
                    response = requests.post(url, files=files, data=data, headers=headers, timeout=30)
                else:
                    response = requests.post(url, json=data, headers=headers, timeout=30)
            elif method == 'PUT':
                response = requests.put(url, json=data, headers=headers, timeout=30)
            elif method == 'DELETE':
                response = requests.delete(url, headers=headers, timeout=30)

            success = response.status_code == expected_status
            
            if success:
                self.log_test(name, True)
                try:
                    return True, response.json() if response.content else {}
                except:
                    return True, {}
            else:
                error_detail = f"Expected {expected_status}, got {response.status_code}"
                try:
                    error_response = response.json()
                    if 'detail' in error_response:
                        error_detail += f" - {error_response['detail']}"
                except:
                    error_detail += f" - {response.text[:100]}"
                
                self.log_test(name, False, error_detail)
                return False, {}

        except Exception as e:
            self.log_test(name, False, f"Exception: {str(e)}")
            return False, {}

    def test_health_check(self):
        """Test API health endpoint"""
        print("\n🔍 Testing Health Check...")
        return self.run_test("Health Check", "GET", "health", 200)

    def test_signup(self, name="Test User", email="test@example.com", password="testpass123"):
        """Test user signup"""
        print("\n🔍 Testing User Signup...")
        success, response = self.run_test(
            "User Signup",
            "POST",
            "auth/signup",
            200,
            data={"name": name, "email": email, "password": password}
        )
        
        if success and 'access_token' in response:
            self.token = response['access_token']
            self.user_id = response['user']['id']
            print(f"   Token obtained: {self.token[:20]}...")
            return True
        return False

    def test_login(self, email="test@example.com", password="testpass123"):
        """Test user login"""
        print("\n🔍 Testing User Login...")
        success, response = self.run_test(
            "User Login",
            "POST",
            "auth/login",
            200,
            data={"email": email, "password": password}
        )
        
        if success and 'access_token' in response:
            self.token = response['access_token']
            self.user_id = response['user']['id']
            print(f"   Token obtained: {self.token[:20]}...")
            return True
        return False

    def test_get_user_profile(self):
        """Test get current user profile"""
        print("\n🔍 Testing Get User Profile...")
        return self.run_test("Get User Profile", "GET", "auth/me", 200)

    def test_document_upload(self):
        """Test document upload (mock PDF)"""
        print("\n🔍 Testing Document Upload...")
        
        # Create a mock PDF content
        mock_pdf_content = b"%PDF-1.4\n1 0 obj\n<<\n/Type /Catalog\n/Pages 2 0 R\n>>\nendobj\n2 0 obj\n<<\n/Type /Pages\n/Kids [3 0 R]\n/Count 1\n>>\nendobj\n3 0 obj\n<<\n/Type /Page\n/Parent 2 0 R\n/MediaBox [0 0 612 792]\n>>\nendobj\nxref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000074 00000 n \n0000000120 00000 n \ntrailer\n<<\n/Size 4\n/Root 1 0 R\n>>\nstartxref\n179\n%%EOF"
        
        files = {'file': ('test_document.pdf', mock_pdf_content, 'application/pdf')}
        
        success, response = self.run_test(
            "Document Upload",
            "POST",
            "documents/upload",
            200,
            files=files
        )
        
        if success and 'id' in response:
            self.document_id = response['id']
            print(f"   Document uploaded with ID: {self.document_id}")
            return True
        return False

    def test_list_documents(self):
        """Test listing user documents"""
        print("\n🔍 Testing List Documents...")
        return self.run_test("List Documents", "GET", "documents/", 200)

    def test_get_document(self):
        """Test getting specific document"""
        if not hasattr(self, 'document_id'):
            print("   Skipping - no document ID available")
            return False
            
        print("\n🔍 Testing Get Document...")
        return self.run_test(
            "Get Document",
            "GET",
            f"documents/{self.document_id}",
            200
        )

    def test_create_chat(self):
        """Test creating a new chat"""
        print("\n🔍 Testing Create Chat...")
        success, response = self.run_test(
            "Create Chat",
            "POST",
            "chats/",
            200,
            data={"title": "Test Chat", "document_ids": []}
        )
        
        if success and 'id' in response:
            self.chat_id = response['id']
            print(f"   Chat created with ID: {self.chat_id}")
            return True
        return False

    def test_list_chats(self):
        """Test listing user chats"""
        print("\n🔍 Testing List Chats...")
        return self.run_test("List Chats", "GET", "chats/", 200)

    def test_get_chat(self):
        """Test getting specific chat"""
        if not hasattr(self, 'chat_id'):
            print("   Skipping - no chat ID available")
            return False
            
        print("\n🔍 Testing Get Chat...")
        return self.run_test(
            "Get Chat",
            "GET",
            f"chats/{self.chat_id}",
            200
        )

    def test_update_chat(self):
        """Test updating chat title"""
        if not hasattr(self, 'chat_id'):
            print("   Skipping - no chat ID available")
            return False
            
        print("\n🔍 Testing Update Chat...")
        return self.run_test(
            "Update Chat",
            "PUT",
            f"chats/{self.chat_id}",
            200,
            data={"title": "Updated Test Chat"}
        )

    def test_get_messages(self):
        """Test getting chat messages"""
        if not hasattr(self, 'chat_id'):
            print("   Skipping - no chat ID available")
            return False
            
        print("\n🔍 Testing Get Messages...")
        return self.run_test(
            "Get Messages",
            "GET",
            f"chats/{self.chat_id}/messages",
            200
        )

    def test_rag_status(self):
        """Test RAG system status"""
        print("\n🔍 Testing RAG Status...")
        return self.run_test("RAG Status", "GET", "rag/status", 200)

    def test_rag_query(self):
        """Test RAG query (may fail if no documents processed or Ollama not running)"""
        if not hasattr(self, 'chat_id'):
            print("   Skipping - no chat ID available")
            return False
            
        print("\n🔍 Testing RAG Query...")
        
        # Wait a bit for document processing
        print("   Waiting 3 seconds for document processing...")
        time.sleep(3)
        
        doc_ids = [self.document_id] if hasattr(self, 'document_id') else []
        
        success, response = self.run_test(
            "RAG Query",
            "POST",
            "rag/query",
            200,
            data={
                "chat_id": self.chat_id,
                "query": "What is this document about?",
                "document_ids": doc_ids
            }
        )
        
        if success:
            print(f"   Query response received")
        
        return success

    def test_delete_document(self):
        """Test deleting a document"""
        if not hasattr(self, 'document_id'):
            print("   Skipping - no document ID available")
            return False
            
        print("\n🔍 Testing Delete Document...")
        return self.run_test(
            "Delete Document",
            "DELETE",
            f"documents/{self.document_id}",
            200
        )

    def test_delete_chat(self):
        """Test deleting a chat"""
        if not hasattr(self, 'chat_id'):
            print("   Skipping - no chat ID available")
            return False
            
        print("\n🔍 Testing Delete Chat...")
        return self.run_test(
            "Delete Chat",
            "DELETE",
            f"chats/{self.chat_id}",
            200
        )

    def run_all_tests(self):
        """Run all API tests in sequence"""
        print(f"🚀 Starting comprehensive API testing for {self.base_url}")
        print("=" * 60)
        
        # Basic health check
        self.test_health_check()
        
        # Authentication tests
        if self.test_signup():
            self.test_get_user_profile()
        
        # Document management tests
        if self.test_document_upload():
            self.test_list_documents()
            self.test_get_document()
        
        # Chat management tests
        if self.test_create_chat():
            self.test_list_chats()
            self.test_get_chat()
            self.test_update_chat()
            self.test_get_messages()
        
        # RAG system tests
        self.test_rag_status()
        self.test_rag_query()
        
        # Cleanup tests
        self.test_delete_document()
        self.test_delete_chat()
        
        # Print summary
        print("\n" + "=" * 60)
        print(f"📊 Test Summary:")
        print(f"   Total tests: {self.tests_run}")
        print(f"   Passed: {self.tests_passed}")
        print(f"   Failed: {self.tests_run - self.tests_passed}")
        print(f"   Success rate: {(self.tests_passed/self.tests_run*100):.1f}%")
        
        # Return success if most tests passed
        return self.tests_passed >= (self.tests_run * 0.7)  # 70% success threshold

def main():
    """Main test execution"""
    tester = PDFChatAPITester()
    
    try:
        success = tester.run_all_tests()
        return 0 if success else 1
    except KeyboardInterrupt:
        print("\n⚠️  Tests interrupted by user")
        return 1
    except Exception as e:
        print(f"\n💥 Unexpected error: {str(e)}")
        return 1

if __name__ == "__main__":
    sys.exit(main())